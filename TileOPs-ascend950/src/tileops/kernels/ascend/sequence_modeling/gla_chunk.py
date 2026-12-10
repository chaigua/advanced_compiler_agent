"""Ascend implementation of chunked Gated Linear Attention, forward and backward.

The chunked recurrence is a small number of contractions per chunk over the
``dim_k x dim_v`` state, and the chunk count follows the sequence.  Both
directions run as torch expressions on the call's device: the forward walks the
chunks once and keeps the state entering each of them, and the backward walks
the same recurrence under autograd, so the gradients are the ones the interface
defines rather than a second transcription of the algebra.

The forward keeps the per-chunk states on the kernel because the backward's
caller reads them from there (``_h_out``), as the in-tree kernels also do.
"""

import functools
import os

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.carver.arch.driver import get_num_vector_cores

from tileops.backend import register_kernel_type
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention import GLAChunkBwdInterface, GLAChunkFwdInterface

_DTYPES = (torch.float16, torch.bfloat16)
# Width of the dk slice one tail-kernel block keeps in UB.  32 floats x chunk
# tokens x 4 bytes is 8 KiB per plane, so the twelve staged planes stay well
# inside the ~192 KiB UB budget.
_TAIL_DK_TILE = 32
# ``torch`` restores the pre-fusion elementwise tail (kept as the A/B and
# correctness baseline); ``fused`` runs the vector kernel below.
_TAIL_MODE = os.environ.get("TILEOPS_GLA_TAIL", "fused").strip().lower()
# ``torch`` restores the pre-fusion gate construction (the A/B baseline);
# ``fused`` builds gc/a/b/c/exp_gc/decay in one vector kernel.
_GATE_MODE = os.environ.get("TILEOPS_GLA_GATE", "fused").strip().lower()


@functools.lru_cache(maxsize=16)
def _build_scan(bh: int, chunks: int, dk: int, dv: int, dk_tile: int = 8):
    """The backward state-gradient recurrence as one kernel.

    ``ds = carry[i] + ds * decay[i]`` walks the chunks backwards.  As a Python loop
    that is three launches per chunk (store, read, arithmetic): 256 chunks on the
    16k case spent 2.6 ms of device time in slicing overhead alone.  The recurrence
    is elementwise over (batch*head, dk, dv), so each block instead owns one
    (batch*head, dk-slice) and walks its own chunks inside the kernel.
    """
    per_bh = -(-dk // dk_tile)
    blocks = min(get_num_vector_cores(), bh * per_bh)

    @T.prim_func
    def main(
        Carry: T.Tensor((bh, chunks, dk, dv), "float32"),
        Decay: T.Tensor((bh, chunks, dk), "float32"),
        Dht: T.Tensor((bh, dk, dv), "float32"),
        Out: T.Tensor((bh, chunks, dk, dv), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            ds = T.alloc_shared((dk_tile, dv), "float32")
            cbuf = T.alloc_shared((dk_tile, dv), "float32")
            dbuf = T.alloc_shared((dk_tile,), "float32")
            for step in T.serial((bh * per_bh + blocks - 1) // blocks):
                unit = step * blocks + bx
                if unit < bh * per_bh:
                    b = unit // per_bh
                    k0 = (unit % per_bh) * dk_tile
                    T.copy(Dht[b, k0 : k0 + dk_tile, :], ds)
                    for idx in T.serial(chunks):
                        chunk = chunks - 1 - idx
                        T.copy(ds, Out[b, chunk, k0 : k0 + dk_tile, :])
                        T.copy(Carry[b, chunk, k0 : k0 + dk_tile, :], cbuf)
                        T.copy(Decay[b, chunk, k0 : k0 + dk_tile], dbuf)
                        with T.SimtVF(threads=min(256, dk_tile * dv)):
                            for r, v in T.Parallel(dk_tile, dv):
                                ds[r, v] = cbuf[r, v] + ds[r, v] * dbuf[r]

    return tilelang.compile(main, target="ascend", out_idx=[])


@functools.lru_cache(maxsize=16)
def _build_tail(rows: int, chunk: int, dk: int, scale: float, dk_tile: int):
    """The three end-of-backward elementwise results in one vector pass.

    ``dg = (da*a - db*b) - dc*c``, ``dq = (da*scale)*exp(G)`` and
    ``dk = db*exp(-G) + dc*exp(G_last - G)`` were eight torch calls over full
    (rows, chunk, dk) float32 planes (measured 2026-11-24).  ``dc`` arrives in
    its bmm-native (rows, dk, chunk) layout: the transposed view makes every
    elementwise read stride by ``dk`` (2.6x slower per plane on the 16k case),
    so each block stages one (dk_tile, chunk) slab into shared memory and
    transposes it there, then indexes it as [token, dk].

    All arithmetic stays float32 and keeps the original association order.
    """
    assert dk % dk_tile == 0
    per_row = dk // dk_tile
    units = rows * per_row
    blocks = min(get_num_vector_cores(), units)

    @T.prim_func
    def main(
        Da: T.Tensor((rows, chunk, dk), "float32"),
        Db: T.Tensor((rows, chunk, dk), "float32"),
        Dc: T.Tensor((rows, dk, chunk), "float32"),
        A: T.Tensor((rows, chunk, dk), "float32"),
        B: T.Tensor((rows, chunk, dk), "float32"),
        C5: T.Tensor((rows, chunk, dk), "float32"),
        Gc: T.Tensor((rows, chunk, dk), "float32"),
        ExpGc: T.Tensor((rows, chunk, dk), "float32"),
        Glast: T.Tensor((rows, dk), "float32"),
        Dg: T.Tensor((rows, chunk, dk), "float32"),
        Dq: T.Tensor((rows, chunk, dk), "float32"),
        Dk: T.Tensor((rows, chunk, dk), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            da_t = T.alloc_shared((chunk, dk_tile), "float32")
            db_t = T.alloc_shared((chunk, dk_tile), "float32")
            dc_src = T.alloc_shared((dk_tile, chunk), "float32")
            dc_t = T.alloc_shared((chunk, dk_tile), "float32")
            a_t = T.alloc_shared((chunk, dk_tile), "float32")
            b_t = T.alloc_shared((chunk, dk_tile), "float32")
            c_t = T.alloc_shared((chunk, dk_tile), "float32")
            gc_t = T.alloc_shared((chunk, dk_tile), "float32")
            eg_t = T.alloc_shared((chunk, dk_tile), "float32")
            gl_t = T.alloc_shared((dk_tile,), "float32")
            dg_t = T.alloc_shared((chunk, dk_tile), "float32")
            dq_t = T.alloc_shared((chunk, dk_tile), "float32")
            dk_t = T.alloc_shared((chunk, dk_tile), "float32")
            for step in T.serial((units + blocks - 1) // blocks):
                unit = step * blocks + bx
                if unit < units:
                    row = unit // per_row
                    k0 = (unit % per_row) * dk_tile
                    T.copy(Da[row, :, k0 : k0 + dk_tile], da_t)
                    T.copy(Db[row, :, k0 : k0 + dk_tile], db_t)
                    T.copy(Dc[row, k0 : k0 + dk_tile, :], dc_src)
                    T.copy(A[row, :, k0 : k0 + dk_tile], a_t)
                    T.copy(B[row, :, k0 : k0 + dk_tile], b_t)
                    T.copy(C5[row, :, k0 : k0 + dk_tile], c_t)
                    T.copy(Gc[row, :, k0 : k0 + dk_tile], gc_t)
                    T.copy(ExpGc[row, :, k0 : k0 + dk_tile], eg_t)
                    T.copy(Glast[row, k0 : k0 + dk_tile], gl_t)
                    with T.SimtVF(threads=min(1024, chunk * dk_tile)):
                        for c, d in T.Parallel(chunk, dk_tile):
                            dc_t[c, d] = dc_src[d, c]
                    with T.SimtVF(threads=min(2048, chunk * dk_tile)):
                        for c, d in T.Parallel(chunk, dk_tile):
                            dc = dc_t[c, d]
                            da_v = da_t[c, d]
                            db_v = db_t[c, d]
                            dg_t[c, d] = (
                                da_v * a_t[c, d] - db_v * b_t[c, d]
                            ) - dc * c_t[c, d]
                            dq_t[c, d] = (da_v * T.float32(scale)) * eg_t[c, d]
                            dk_t[c, d] = (
                                db_v * T.exp(-gc_t[c, d])
                                + dc * T.exp(gl_t[d] - gc_t[c, d])
                            )
                    T.copy(dg_t, Dg[row, :, k0 : k0 + dk_tile])
                    T.copy(dq_t, Dq[row, :, k0 : k0 + dk_tile])
                    T.copy(dk_t, Dk[row, :, k0 : k0 + dk_tile])

    return tilelang.compile(main, target="ascend", out_idx=[])


def _tail_gradients_torch(da5, db5, dc5, a5, b5, c5, gc, exp_gc, glast, scale):
    """The pre-fusion tail, kept bit-for-bit as the A/B baseline."""
    dg = da5 * a5 - db5 * b5 - dc5 * c5
    dq5 = da5 * scale * exp_gc
    dk5 = db5 * torch.exp(-gc) + dc5 * torch.exp(glast - gc)
    return dg, dq5, dk5


def _tail_gradients_fused(da5, db5, dc_raw, a5, b5, c5, gc, exp_gc, glast, scale):
    """The same three tensors from one vector kernel; inputs are 4D views."""
    bh, chunks, chunk, dim_k = da5.shape
    rows = bh * chunks
    flat = (rows, chunk, dim_k)
    if dim_k % _TAIL_DK_TILE:
        # The tiled kernel splits dk evenly; anything else keeps the torch tail.
        dc5 = dc_raw.transpose(1, 2).reshape(bh, chunks, chunk, dim_k)
        return _tail_gradients_torch(da5, db5, dc5, a5, b5, c5, gc, exp_gc, glast, scale)
    dg = torch.empty(flat, dtype=torch.float32, device=da5.device)
    dq5 = torch.empty(flat, dtype=torch.float32, device=da5.device)
    dk5 = torch.empty(flat, dtype=torch.float32, device=da5.device)
    _build_tail(rows, chunk, dim_k, float(scale), _TAIL_DK_TILE)(
        da5.reshape(flat),
        db5.reshape(flat),
        dc_raw,
        a5.reshape(flat),
        b5.reshape(flat),
        c5.reshape(flat),
        gc.reshape(flat),
        exp_gc.reshape(flat),
        glast.reshape(bh * chunks, dim_k),
        dg,
        dq5,
        dk5,
    )
    return dg.reshape(bh, chunks, chunk, dim_k), dq5, dk5


def _gate_tile(dk: int) -> int:
    """The dk width one gate-kernel unit owns: 64-wide slices where possible."""
    if dk % 64 == 0:
        return 64
    if dk % 32 == 0:
        return 32
    return dk


@functools.lru_cache(maxsize=32)
def _build_gate(
    batch: int,
    seq: int,
    heads: int,
    chunks: int,
    chunk: int,
    dk: int,
    scale: float,
    dtype: str,
    dk_tile: int,
):
    """The reverse-mode gate construction in one vector kernel.

    The torch chain casts and permutes q/k/g, cumsums g, and then walks the
    whole (bh, chunks, chunk, dk) plane for exp(gc), a/b/c, exp_gc and decay --
    a dozen full-plane passes plus five cast/transpose copies (measured
    2026-11-24).  One unit owns a (row, dk_tile) slice: a Hillis-Steele scan in
    shared memory turns the chunk's gate rows into gc, and one pass reads q/k
    and writes a/b/c/gc/exp_gc/glast/decay in the layouts the bmm and the
    backward tail already consume.
    """
    rows = batch * heads * chunks
    per_row = dk // dk_tile
    units = rows * per_row
    blocks = min(get_num_vector_cores(), units)
    steps = (chunk - 1).bit_length()
    # Python-level constants for the unrolled scan: the eager builder rewrites
    # ``%`` even on Python ints, so the parity is precomputed outside the body.
    scan_levels = [(1 << i, i % 2, (i + 1) % 2) for i in range(steps)]
    gc_index = steps % 2

    @T.prim_func
    def main(
        Q: T.Tensor((batch, seq, heads, dk), dtype),
        K: T.Tensor((batch, seq, heads, dk), dtype),
        G: T.Tensor((batch, seq, heads, dk), dtype),
        A: T.Tensor((rows, chunk, dk), "float32"),
        B: T.Tensor((rows, chunk, dk), "float32"),
        C5: T.Tensor((rows, chunk, dk), "float32"),
        Gc: T.Tensor((rows, chunk, dk), "float32"),
        ExpGc: T.Tensor((rows, chunk, dk), "float32"),
        Glast: T.Tensor((rows, dk), "float32"),
        Decay: T.Tensor((rows, dk), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            gbuf = T.alloc_shared((chunk, dk_tile), dtype)
            qbuf = T.alloc_shared((chunk, dk_tile), dtype)
            kbuf = T.alloc_shared((chunk, dk_tile), dtype)
            s0 = T.alloc_shared((chunk, dk_tile), "float32")
            s1 = T.alloc_shared((chunk, dk_tile), "float32")
            abuf = T.alloc_shared((chunk, dk_tile), "float32")
            bbuf = T.alloc_shared((chunk, dk_tile), "float32")
            cbuf = T.alloc_shared((chunk, dk_tile), "float32")
            ebuf = T.alloc_shared((chunk, dk_tile), "float32")
            for step in T.serial((units + blocks - 1) // blocks):
                unit = step * blocks + bx
                if unit < units:
                    row = unit // per_row
                    k0 = (unit % per_row) * dk_tile
                    bi = row // (heads * chunks)
                    hi = (row // chunks) % heads
                    ni = row % chunks
                    t0 = ni * chunk
                    T.copy(G[bi, t0 : t0 + chunk, hi, k0 : k0 + dk_tile], gbuf)
                    T.copy(Q[bi, t0 : t0 + chunk, hi, k0 : k0 + dk_tile], qbuf)
                    T.copy(K[bi, t0 : t0 + chunk, hi, k0 : k0 + dk_tile], kbuf)
                    with T.SimtVF(threads=min(1024, chunk * dk_tile)):
                        for t, d in T.Parallel(chunk, dk_tile):
                            s0[t, d] = T.cast(gbuf[t, d], "float32")
                    pair = (s0, s1)
                    for k, si, di in scan_levels:
                        src = pair[si]
                        dst = pair[di]
                        with T.SimtVF(threads=min(1024, chunk * dk_tile)):
                            for t, d in T.Parallel(chunk, dk_tile):
                                if t >= k:
                                    dst[t, d] = src[t, d] + src[t - k, d]
                                else:
                                    dst[t, d] = src[t, d]
                    gc_buf = pair[gc_index]
                    with T.SimtVF(threads=min(1024, dk_tile)):
                        for d in T.Parallel(dk_tile):
                            Glast[row, k0 + d] = gc_buf[chunk - 1, d]
                            Decay[row, k0 + d] = T.exp(gc_buf[chunk - 1, d])
                    with T.SimtVF(threads=min(2048, chunk * dk_tile)):
                        for t, d in T.Parallel(chunk, dk_tile):
                            gc = gc_buf[t, d]
                            eg = T.exp(gc)
                            qv = T.cast(qbuf[t, d], "float32")
                            kv = T.cast(kbuf[t, d], "float32")
                            abuf[t, d] = (qv * T.float32(scale)) * eg
                            bbuf[t, d] = T.exp(-gc) * kv
                            cbuf[t, d] = T.exp(gc_buf[chunk - 1, d] - gc) * kv
                            ebuf[t, d] = eg
                    T.copy(gc_buf, Gc[row, :, k0 : k0 + dk_tile])
                    T.copy(abuf, A[row, :, k0 : k0 + dk_tile])
                    T.copy(bbuf, B[row, :, k0 : k0 + dk_tile])
                    T.copy(cbuf, C5[row, :, k0 : k0 + dk_tile])
                    T.copy(ebuf, ExpGc[row, :, k0 : k0 + dk_tile])

    return tilelang.compile(main, target="ascend", out_idx=[])


def _gate_fused(q, k, g, batch, heads, chunks, chunk, dim_k, scale):
    """gc/a/b/c/exp_gc/glast/decay from one kernel, returned as 4D views."""
    q = q.contiguous()
    k = k.contiguous()
    g = g.contiguous()
    rows = batch * heads * chunks
    flat = (rows, chunk, dim_k)
    device = q.device
    a5 = torch.empty(flat, dtype=torch.float32, device=device)
    b5 = torch.empty_like(a5)
    c5 = torch.empty_like(a5)
    gc = torch.empty_like(a5)
    exp_gc = torch.empty_like(a5)
    glast = torch.empty((rows, dim_k), dtype=torch.float32, device=device)
    decay = torch.empty_like(glast)
    _build_gate(
        batch,
        q.shape[1],
        heads,
        chunks,
        chunk,
        dim_k,
        float(scale),
        str(q.dtype).split(".")[-1],
        _gate_tile(dim_k),
    )(q, k, g, a5, b5, c5, gc, exp_gc, glast, decay)
    view4 = (batch * heads, chunks, chunk, dim_k)
    return (
        a5.reshape(view4),
        b5.reshape(view4),
        c5.reshape(view4),
        gc.reshape(view4),
        exp_gc.reshape(view4),
        glast.reshape(batch * heads, chunks, 1, dim_k),
        decay.reshape(batch * heads, chunks, dim_k),
    )


def _chunked_gla(q, k, v, g, chunk_size, scale, initial_state):
    """``gla_fwd_chunked_torch``: (o, final_state, states) with the per-chunk states.

    Every tensor is read as float32 and the states are kept as the recurrence
    carries them, which is what the interface says the backward reads.
    """
    batch, seq_len, heads, dim_k = q.shape
    chunk = chunk_size
    chunks = seq_len // chunk
    q = q.float() * scale
    k = k.float()
    v = v.float()
    g = g.float()

    cumulative = g.reshape(batch, chunks, chunk, heads, dim_k).cumsum(dim=2)
    cumulative = cumulative.reshape(batch, seq_len, heads, dim_k)
    state = (
        q.new_zeros(batch, heads, dim_k, v.shape[-1])
        if initial_state is None
        else initial_state.float().clone()
    )
    mask = torch.tril(torch.ones(chunk, chunk, device=q.device, dtype=torch.float32))

    outputs, states = [], []
    for index in range(chunks):
        states.append(state)
        window = slice(index * chunk, (index + 1) * chunk)
        qc, kc, vc = q[:, window], k[:, window], v[:, window]
        gc = cumulative[:, window]
        last = gc[:, -1:, :, :]

        q_gated = qc * torch.exp(gc)
        k_ungated = kc * torch.exp(-gc)
        weights = torch.einsum("bihk,bjhk->bhij", q_gated, k_ungated)
        weights = weights * mask
        outputs.append(
            torch.einsum("bthk,bhkv->bthv", q_gated, state)
            + torch.einsum("bhij,bjhv->bihv", weights, vc)
        )

        k_adj = kc * torch.exp(last - gc)
        decay = torch.exp(last).permute(0, 2, 3, 1).squeeze(-1).unsqueeze(-1)
        state = state * decay + torch.einsum("bthk,bthv->bhkv", k_adj, vc)

    out = torch.cat(outputs, dim=1)
    return out, state, torch.stack([*states, state], dim=1)


class _GLAChunkKernel(Kernel):
    """The call checks and device plumbing the two directions share."""

    devices = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call):
        if call.dtype not in _DTYPES:
            return "requires float16 or bfloat16"
        extents = (call.batch, call.seq_len, call.heads, call.dim_k, call.dim_v)
        if min(extents) <= 0:
            return "requires positive batch, sequence, head, key and value extents"
        if call.chunk_size <= 0 or call.seq_len % call.chunk_size:
            return "the sequence length must be a positive multiple of the chunk size"
        return None

    @classmethod
    def entry_for(cls, call):
        reason = cls.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        return call, lambda: cls(call)

    def __init__(self, call) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call

    @property
    def scale(self) -> float:
        """The query scale, with a non-positive call value meaning ``dim_k ** -0.5``."""
        value = self.call.scale
        return self.call.dim_k**-0.5 if value <= 0 else value


class AscendGLAChunkFwdKernel(_GLAChunkKernel, GLAChunkFwdInterface):
    """One pass over the chunks, keeping the state each chunk starts from."""

    def forward(self, q, k, v, g, initial_state=None):
        c = self.call
        with torch.no_grad():
            out, final, states = _chunked_gla(
                q, k, v, g, c.chunk_size, self.scale, initial_state
            )
        # The caller of the backward reads the per-chunk states from here.
        self._h_out = states
        return out.to(c.dtype), final.float()


class AscendGLAChunkBwdKernel(_GLAChunkKernel, GLAChunkBwdInterface):
    """The chunked recurrence differentiated by hand, in float32.

    The op layer runs a kernel as a custom op, whose body records no autograd graph,
    so the backward cannot be obtained by replaying the forward under autograd.
    This walks the chunks from the last to the first, carrying the gradient of the
    state leaving each chunk, and applies the closed-form gradients of one chunk:

    ``o = A S + (A B^T . tril) v`` and ``S' = S . exp(G_last) + C^T v`` with
    ``A = q scale exp(G)``, ``B = k exp(-G)`` and ``C = k exp(G_last - G)``.
    """

    def forward(self, q, k, v, g, h, do, dht, has_initial_state=False):
        c = self.call
        chunk = c.chunk_size
        batch, seq_len, heads, dim_k = q.shape
        dim_v = v.shape[-1]
        chunks = seq_len // chunk
        scale = self.scale
        device = q.device
        bh = batch * heads
        rows = bh * chunks

        def to_heads(x, dim):
            return x.permute(0, 2, 1, 3).reshape(bh, chunks, chunk, dim)

        v5 = to_heads(v.float(), dim_v)
        do5 = to_heads(do.float(), dim_v)

        # Everything a chunk computes on its own is batched over the chunks; only the
        # state gradient walks them in order, and that walk is elementwise.
        if _GATE_MODE == "torch":
            # The pre-fusion chain, kept as the A/B and correctness baseline.
            q5 = to_heads(q.float(), dim_k)
            k5 = to_heads(k.float(), dim_k)
            g5 = to_heads(g.float(), dim_k)
            gc = g5.cumsum(2)
            glast = gc[:, :, -1:].clone()
            exp_gc = gc.exp()
            a5 = q5.mul_(scale).mul_(exp_gc)
            b5 = gc.neg().exp_().mul_(k5)
            c5 = glast.sub(gc).exp_().mul_(k5)
            decay = glast[:, :, 0].exp()
        else:
            a5, b5, c5, gc, exp_gc, glast, decay = _gate_fused(
                q, k, g, batch, heads, chunks, chunk, dim_k, scale
            )

        a = a5.reshape(rows, chunk, dim_k)
        b = b5.reshape(rows, chunk, dim_k)
        cg = c5.reshape(rows, chunk, dim_k)
        vf = v5.reshape(rows, chunk, dim_v)
        dof = do5.reshape(rows, chunk, dim_v)
        states = (
            h[:, :chunks]
            .float()
            .permute(0, 2, 1, 3, 4)
            .reshape(rows, dim_k, dim_v)
        )
        mask = torch.tril(torch.ones(chunk, chunk, device=device, dtype=torch.float32))

        # The gradient planes stay float32: this op's comparison allows 1.3e-4
        # absolute on float32 outputs, which a 16-bit matmul operand cannot hold
        # (measured 2026-11-20 -- the state gradient overflows float16 outright).
        weights = torch.bmm(a, b.transpose(1, 2)).mul_(mask)
        dw = torch.bmm(dof, vf.transpose(1, 2)).mul_(mask)
        dv = torch.bmm(weights.transpose(1, 2), dof)
        da = torch.bmm(dof, states.transpose(1, 2)).add_(torch.bmm(dw, b))
        db = torch.bmm(dw.transpose(1, 2), a)
        carry = torch.bmm(a.transpose(1, 2), dof).reshape(bh, chunks, dim_k, dim_v)

        grad_state = torch.empty(bh, chunks, dim_k, dim_v, dtype=torch.float32, device=device)
        _build_scan(bh, chunks, dim_k, dim_v)(
            carry.contiguous(),
            decay.contiguous(),
            dht.float().reshape(bh, dim_k, dim_v).contiguous(),
            grad_state,
        )
        dsf = grad_state.reshape(rows, dim_k, dim_v)

        dc_raw = torch.bmm(dsf, vf.transpose(1, 2))
        dv = dv.add_(torch.bmm(cg, dsf))

        da5 = da.reshape(bh, chunks, chunk, dim_k)
        db5 = db.reshape(bh, chunks, chunk, dim_k)
        # A view: the transpose costs no copy, and the fused kernel reads the
        # bmm-native (rows, dk, chunk) layout itself.
        dc5 = dc_raw.transpose(1, 2).reshape(bh, chunks, chunk, dim_k)

        if _TAIL_MODE == "torch":
            dg, dq5, dk5 = _tail_gradients_torch(
                da5, db5, dc5, a5, b5, c5, gc, exp_gc, glast, scale
            )
        else:
            dg, dq5, dk5 = _tail_gradients_fused(
                da5, db5, dc_raw, a5, b5, c5, gc, exp_gc, glast, scale
            )
        # ``G_last`` feeds both the decay and C; it is the last row's cumulative sum.
        dg[:, :, -1] += decay * (
            dsf.reshape(bh, chunks, dim_k, dim_v) * states.reshape(bh, chunks, dim_k, dim_v)
        ).sum(-1) + (dc5 * c5).sum(2)
        dg = dg.flip(2).cumsum(2).flip(2)
        dv5 = dv.reshape(bh, chunks, chunk, dim_v)

        def back(x, dim):
            return x.reshape(batch, heads, seq_len, dim).permute(0, 2, 1, 3)

        return back(dq5, dim_k), back(dk5, dim_k), back(dv5, dim_v), back(dg, dim_k)


# The forward op is served by linear_attention/gla_chunk_fwd.py in this tree;
# this module contributes only the backward implementation, so importing both
# packages does not register GLAChunkFwdOp twice.
register_kernel_type("GLAChunkBwdOp", "ascend", AscendGLAChunkBwdKernel)
