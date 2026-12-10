"""Existing SSD correctness cases retained for later acceptance runs."""

import pytest
import torch

from tests.workload_test_base import TestBase
from tileops.ops.mamba.ssd_chunk_state import SSDChunkStateFwdOp
from workloads.device import run_device
from workloads.mamba import (
    SSDChunkStateFwdFixture,
    SSDChunkStateFwdWorkload,
    ssd_chunk_state_fwd_ref,
)
from workloads.numerics import compare_outputs


class SSDChunkStateFwdTest(SSDChunkStateFwdWorkload, TestBase):
    pass


@SSDChunkStateFwdFixture
def test_ssd_chunk_state_fwd(
    batch,
    num_chunks,
    chunk_len,
    n_heads,
    d_head,
    d_state,
    n_groups,
    dtype,
    tune,
    has_seq_idx,
):
    test = SSDChunkStateFwdTest(
        batch,
        num_chunks,
        chunk_len,
        n_heads,
        d_head,
        d_state,
        n_groups,
        dtype,
        has_seq_idx,
    )
    op = SSDChunkStateFwdOp()
    if tune:
        op.request_tune()
    inputs = test.gen_inputs()
    test.check(op, *inputs)


@pytest.mark.smoke
def test_ssd_chunk_state_fwd_seq_idx_semantics():
    """Exercise negative chunk ends and the optional unmasked path."""
    batch, num_chunks, chunk_len = 1, 2, 64
    n_heads, d_head, d_state, n_groups = 4, 64, 32, 1
    dtype = torch.float16
    b, c, Q, h, p, n, g = (
        batch,
        num_chunks,
        chunk_len,
        n_heads,
        d_head,
        d_state,
        n_groups,
    )
    seq_len = c * Q

    x = torch.randn(b, seq_len, h, p, dtype=dtype, device=run_device()) * 0.1
    Bmat = torch.randn(b, seq_len, g, n, dtype=dtype, device=run_device()) * 0.1
    dA_cumsum = -torch.rand(
        b, h, c, Q, dtype=torch.float32, device=run_device()
    ).cumsum(-1)
    dt = torch.rand(b, h, c, Q, dtype=torch.float32, device=run_device()) * 0.1 + 0.01

    # First chunk ends with seq_idx == -1 (whole chunk should zero out).
    # Second chunk is a normal sequence (seq_idx == 1 throughout).
    seq_idx = torch.ones(b, seq_len, dtype=torch.int32, device=run_device())
    seq_idx[:, :Q] = -1

    op = SSDChunkStateFwdOp()
    out = op(x, Bmat, dt, dA_cumsum, seq_idx)
    ref = ssd_chunk_state_fwd_ref(x, Bmat, dt, dA_cumsum, g, seq_idx=seq_idx)

    workload = SSDChunkStateFwdWorkload(b, c, Q, h, p, n, g, dtype, True)
    compare_outputs(out, ref, workload.verification(x))

    # Pin the semantic: chunk 0 (seq_idx == -1 throughout) must be exactly zero;
    # chunk 1 (seq_idx == 1 throughout) must have non-zero state.
    assert torch.count_nonzero(out[:, 0]) == 0
    assert out[:, 1].abs().max().item() > 0

    poison = torch.full((b, seq_len), -1, dtype=torch.int32, device=run_device())
    torch.accelerator.synchronize()
    del poison
    out = op(x, Bmat, dt, dA_cumsum)
    ref = ssd_chunk_state_fwd_ref(x, Bmat, dt, dA_cumsum, g)
    compare_outputs(out, ref, workload.verification(x))
