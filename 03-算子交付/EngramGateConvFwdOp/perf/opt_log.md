# opt_log.md — `EngramGateConvFwdOp` Stage-4 round 4: instruction density (threads / rows / lanes)

- Task: `examples/engram_gate_conv_perf4` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py`
  sha256 `3a2c4f5324a46e463a3e92fdda51b732b0fded6adf0cc773d34bdc1b43581638`, copied verbatim to `perf_opt/fwd_baseline.py`.
- Output: `perf_opt/EngramGateConvFwdOp.py` — **byte-identical** to the baseline (same sha256): the round's
  lever has no qualifying site in this kernel, so the deployed best is unchanged (zero regression).
- Metric: task-platform `msopprof` kernel-only **Task Duration(us)** (`measurement.scope=kernel`,
  `raw_evidence_field=msprof_raw_path`); adjudicated with `tileops-report run --op EngramGateConvFwdOp --prof-mode msprof`
  (cwd `examples/TileOPs`). Exploration uses `perf_opt/diagnose_fwd.py` (one operator call under `msopprof`,
  full pipe set, median of 3 capture processes).

## 1. Performance Test Data

| kernel_id | workload_id | dtype | baseline_us (run-1) | run-2 | final_us (median) |
|---|---|---|---:|---:|---:|
| `…/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main` | train-s96-bfloat16 | bf16 | 8.527 | 8.074 | **8.301** |
| 同上 | train-s64-float16 | fp16 | 6.326 | 6.347 | **6.337** |
| 同上 | train-s128-bfloat16 | bf16 | 5.805 | 5.672 | **5.739** |

smoke: `train-s32-float16` (first manifest row, `pytest.mark.smoke`) — precision only; the op's pytest gate
passed in every production run. skipped: none.

Retained reports: `reports/tileops/20261203_100607_632701_EngramGateConvFwdOp`,
`…20261203_101050_000063_…` (both `status=passed`). The file is unchanged, so the two runs are two
measurements of the same sha: the s96 spread (8.53 vs 8.07, 5.5%) **is** the harness run-to-run noise.

Launch shape (s96 = M 3, seq 96, d 768): one AIV launch, `grid = 48` blocks (RC=6 owned rows + 3 causal
halo rows each), `Block Dim 48`.

## 2. The judgement: is there any `threads` / `rows` / `lanes` widening to do?

This kernel contains **no `T.Parallel` at all** — every computation is an explicit `T.simd.*` instruction
inside a `T.SimdVF()` region, so the "`T.Parallel(n)` under `threads=T` unrolls into `ceil(n/T)`
instructions" mechanism simply has no handle here. What remains:

| candidate site | extent | "threads" | `ceil(extent/threads)` | widening available? |
|---|---|---:|---:|---|
| `for i in T.serial(rc + 3)` row pipeline | 9 rows (rc=6) | – | – | serial by construction (ring window carried across rows) |
| `for ch in T.serial(nchunks)` (5 passes per row: stats, vhat, g, conv) | 12 chunks (d 768 / VL 64) | – | – | each chunk is **one 64-lane fp32 vector instruction = one full vector register** |
| `vcvt … dist="UNPK_B16"` 16-bit staging loads | 64 elements | – | – | a 2048-bit register holds 128 bf16 lanes (see §2.2) |
| `for hz in T.serial(3)` halo zero fill | 3 | – | – | no |
| `for p in T.unroll(taps)` conv taps | 4 | – | – | no |

### 2.1 lanes: already the hardware vector-register width

`tilelang/ascend/language/simd.py::_vreg_lanes` computes the lane count as `2048 // elem_bits`, i.e. a
2048-bit vector register: **64 lanes for fp32**, 128 for 16-bit, 256 for 8-bit. `VL = 64` in the kernel is
exactly that fp32 width, so "lane 64 → 128" is impossible for the fp32 arithmetic that dominates this
kernel (stats, sigmoid, SiLU, conv accumulate). Measured proof that the kernel is issue-bound at that
width: the per-row vector time is `vec / rows = 4.46 µs / 9 = 0.50 µs` per row, and the backward kernel —
a different program with the same 64-lane shape — measures 6.23 µs / 12 rows = **0.52 µs/row**. Same code
shape, same width, same cost per row: there is no spare lane to exploit.

### 2.2 The one remaining lane widening, and why it is not worth a rewrite

The 16-bit staging path (`vld(..., dist="UNPK_B16")`, 64 half-words per instruction) leaves half of the
2048-bit register unused: a plain `vld` of a 16-bit buffer returns `bf16x128`, and `vcvt(..., part=0/1)`
splits it into the two 64-lane fp32 halves. This would remove **one `vld` per two chunks** out of ~11
instructions per chunk in the load-heavy passes — an estimated **1–2%** end-to-end (unverified estimate, not
measured: it is a rewrite of ~20 load sites with a bit-exactness question on the `part` ordering). Recorded
as the concrete follow-up rather than shipped unvalidated.

### 2.3 rows: measured sweep, RC=6 is the one-wave optimum

The tile rule picks `RC` = smallest divisor of `seq_len` with `M·nch ≤ 56`. Measured sweep at s96 with the
production rule kept and only the constant forced (`_divisors`/`MIN_GRID` logic untouched):

| arm | RC | grid | rows computed per block | `mem_bar(VST_VLD)` per block | Task Duration(us) | vec | scalar | mte2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fwd_r1_rc4` | 4 | 72 (2 waves) | 7 | 4 | 11.952 | 3.33 | 3.14 | 1.68 |
| **baseline (current best)** | **6** | **48 (1 wave)** | **9** | **6** | **8.533** | **4.46** | **2.62** | **1.61** |
| `fwd_r1_rc8` | 8 | 36 | 11 | 8 | 8.809 | 5.29 | 1.73 | 1.47 |
| `fwd_r1_rc12` | 12 | 24 | 15 | 12 | 11.110 | 7.42 | 1.54 | 1.56 |

Barrier count per *wave* is what matters: RC=6 keeps 48 blocks in **one** wave (6 barriers), RC=4 needs two
waves (2 × 4 = 8 effective) and RC=8/12 reduce barriers but lengthen the per-block critical path (rows
computed), which is what the wall time follows. RC=6 is the fixed point of

`max_owned_rows = ceil(M·seq / 56) = ceil(288/56) = 6` → `rows_per_block = 6 + 3 = 9`,

i.e. no legal RC can have a shorter critical path on one wave. This matches the measurement exactly.

Correctness of the sweep arms: 9/11 L0 cases pass with `max_diff` identical to the baseline; the two
failures are the build-time assertion `RC=8 (4) does not divide seq_len=1/2` on the two tiny smoke cases
(`seq_len ∈ {1,2}`), i.e. an artefact of forcing the constant, not a numerical difference. The arms are
diagnostic probes only and were not adopted (they are also slower).

## 3. Iteration log — candidate vs current best

Metric = `Task Duration` (`msopprof`, kernel scope). "current best" = the deployed sha `3a2c4f53`.

| round | candidate | single optimisation point | s96 (us) | vs current best | L0 | outcome |
|---|---|---|---:|---:|---|---|
| 0 | `fwd_baseline` | **current best** | 8.533 | – | PASS | reference |
| 1 | `fwd_r1_rc4` | rows per block RC 6 → 4 | 11.952 | +40% | 9/11 (divisibility assert on seq 1/2) | rejected |
| 1 | `fwd_r1_rc8` | rows per block RC 6 → 8 | 8.809 | +3.2% | 9/11 (same) | rejected |
| 1 | `fwd_r1_rc12` | rows per block RC 6 → 12 | 11.110 | +30% | not run (12 > RC=8 already worse) | rejected |
| 1 | (analysis) | lanes 64 → 128 (fp32) | – | – | – | **not possible**: 64 = 2048-bit register / 32-bit element |
| 1 | (analysis) | threads widening | – | – | – | **not applicable**: no `T.Parallel` in the kernel |
| 1 | (analysis) | 128-lane 16-bit staging loads | – | est. 1–2% | – | recorded as follow-up (§2.2) |

No valid branch improved on current best ⇒ `tuning_status = no_gain`, delivered file byte-identical.

## 4. Final summary

`perf_opt/EngramGateConvFwdOp.py` = the deployed sha `3a2c4f53…` verbatim.

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s96-bfloat16 | 8.527 | 8.301 | engram_fwd_r4_final_unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s64-float16 | 6.326 | 6.337 | engram_fwd_r4_final_unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s128-bfloat16 | 5.805 | 5.739 | engram_fwd_r4_final_unchanged |

`final_us` is the median of the two production runs of the **same** file; the baseline column is run-1.
No candidate was adopted, so nothing regressed.

### Targets

| target | result | met |
|---|---|---|
| s96 ≤ 8.3 | 8.301 median (8.527 / 8.074 across the two runs) | ✅ at the median, i.e. **inside the ±5% run-to-run spread of the unchanged best** — not an optimisation result |
| 其余 shape 不回退 | identical file | ✅ |

Stop reason: `blocked` for this lever — every remaining instruction-density candidate is either
inapplicable (no `T.Parallel`, lanes at the register width) or already at its one-wave optimum (RC).
The operator's real remaining levers are outside B1 (fewer instructions per element, or removing the 3-row
halo recompute / the `g` recompute pass that the earlier scalarisation audit costed at −1.64 µs with a
barrier that cancels the saving).

## 5. Skill Retrospective

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP-engram-no-threads-lever | D | A fully hand-written `T.simd.*` kernel has **no** `threads` lever: the instruction-density mechanism is a property of `T.Parallel`, and this kernel contains none. Any "widen threads" sweep applied blindly to such a kernel is a no-op — the audit must first grep for `T.Parallel` | §2 table; `grep T.Parallel` = 0 in both engram kernels | `perf_opt/EngramGateConvFwdOp.py` | tilelang 0.1.15 |
| BP-fp32-lane-ceiling-64 | D | `_vreg_lanes = 2048 // elem_bits` ⇒ fp32 arithmetic is capped at **64 lanes**; "lane 64→128" is only a 16-bit/8-bit path (128/256 lanes). The measured per-row vector cost (0.50 µs fwd / 0.52 µs bwd) is identical across the two kernels, i.e. it is set by the width, not by the program | §2.1 | `diagnose_fwd.py`, `bwd` harness | tilelang 0.1.15 |
| BP-rows-one-wave-optimum | D/P | When a block owns `rc` rows plus a fixed halo `h`, the one-wave optimum is `rc = ceil(total_rows / cores)`; both smaller (2 waves) and larger (longer critical path) RC lose. Measured 11.95 / 8.53 / 8.81 / 11.11 µs for RC 4/6/8/12 at s96 | §2.3 | `fwd_r1_rc*` | tilelang 0.1.15 |
| BP-bwd-rc-ub-cap | D | The Engram backward's RC is **UB-capacity capped**: RC=8 needs `250368 B × 1.1 > 253952 B` and is refused at build time, so RC=6 is both the one-wave optimum and the largest that fits | §2 (bwd log) | `bwd_r1_rc8.py` build error | tilelang 0.1.15 |
