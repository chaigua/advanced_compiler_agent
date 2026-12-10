# opt_log.md — `EngramGateConvBwdOp` Stage-4 round 6: instruction density (threads / rows / lanes)

- Task: `examples/engram_gate_conv_bwd_perf6` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py`
  sha256 `65c3133c38ec86ba26db72e90d620c2c4cac8c079b04e1a211fde0b11668ec81`, copied verbatim to `perf_opt/bwd_baseline.py`.
- Output: `perf_opt/EngramGateConvBwdOp.py` — **byte-identical** to the baseline (same sha256): the round's
  lever has no qualifying site in this kernel, so the deployed best is unchanged (zero regression).
- Metric: task-platform `msopprof` kernel-only **Task Duration(us)**; adjudicated with
  `tileops-report run --op EngramGateConvBwdOp --prof-mode msprof` (cwd `examples/TileOPs`). `T_op` = the sum
  of the two launches (fused compute + ordered reduce). Exploration: `perf_opt/diagnose_bwd.py`
  (`msopprof --launch-count=2`, one operator call, per-launch pipe times, 3 capture processes).

## 1. Performance Test Data

| kernel_id | workload_id | dtype | baseline_us (run-1) | run-2 | final_us (median) |
|---|---|---|---:|---:|---:|
| `…/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main` | train-s96-bfloat16 | bf16 | 12.736 | 13.195 | **12.966** |
| 同上 | train-s64-float16 | fp16 | 8.847 | 8.519 | **8.683** |
| 同上 | train-s128-bfloat16 | bf16 | 6.999 | 7.508 | **7.254** |

smoke: `train-s32-float16` (first manifest row, `pytest.mark.smoke`) — precision only; the op's pytest gate
passed in both production runs. skipped: none.

Retained reports: `reports/tileops/20261203_101426_789861_EngramGateConvBwdOp`,
`…20261203_101746_464199_…`. The file is unchanged, so those are two measurements of the same sha; the
s96 spread (12.74 vs 13.20) is the harness run-to-run noise.

Launch shape (s96 = M 3, seq 96, d 768): launch 1 = fused compute, `Block Dim 48` (RC=6 owned rows,
`rc + 2·LEAD = 12` rows of work per block); launch 2 = ordered reduce, `Block Dim 36` (6 gradient groups ×
6 column tiles of 128).

## 2. The judgement: is there any `threads` / `rows` / `lanes` widening to do?

No `T.Parallel` anywhere (all compute is explicit `T.simd.*` inside `T.SimdVF()`), so the `ceil(n/T)`
mechanism has no handle. The three candidate knobs:

| candidate | extent | widening available? |
|---|---|---|
| `for ch in T.serial(nchunks)` (every pass, both launches) | 12 chunks (d 768 / VL 64) | no — each chunk is one 64-lane fp32 vector instruction = one full 2048-bit register (`_vreg_lanes = 2048 // 32 = 64`) |
| `for i in T.serial(rc + 2*LEAD)` row run | 12 rows (RC=6) | no — serial by construction (d_silu leads the gradient by LEAD rows) |
| launch-2 column tiles (`reduce_layout`) | width 128 = 2 vregs, 36 blocks | already the maximum one-wave multiple of 6 (`6·tiles ≤ 54`; VL-granular width forces `tiles = 6`) |

Measured proof that the kernel is issue-bound at the 64-lane width: `vec / rows = 6.23 µs / 12 = 0.52 µs`
per row — the same as the forward's 0.50 µs/row. Two different programs, same cost per row ⇒ the per-row
cost is set by the lane width and the instruction count, not by anything tunable by `threads`.

### 2.1 rows: measured sweep (RC=4 / 6 / 8)

| arm | RC | grid | rows of work per block | Task Duration(us) | L1 | L2 |
|---|---:|---:|---:|---:|---:|---:|
| `bwd_r1_rc4` | 4 | 72 (2 waves) | 10 | 17.271 | 13.90 | 3.11 |
| **baseline (current best)** | **6** | **48 (1 wave)** | **12** | **13.201** | **10.38** | **2.70** |
| `bwd_r1_rc8` | 8 | 36 | 14 | **build refused** | – | – |

RC=8 is **UB-capacity blocked** at d=768: `_ub_footprint` = 250368 B and `×1.1 > 253952 B` ⇒
`ValueError: UB footprint 250368 B x1.1 exceeds 253952 B`. So RC=6 is simultaneously the one-wave optimum
(`max_owned_rows = ceil(288/56) = 6`, `12 rows/block`) and the largest RC that fits UB — there is no room
on either side.

Launch 2 (`reduce_layout`): `tiles = 6`, `width = 128`, 36 blocks = `6·tiles` with `6·tiles ≤ 54`, i.e. the
maximum one-wave multiple of the 6 gradient groups; `width` is VL-granular, so `tiles = 9` (54 blocks) would
need `width = 96`, which is not a vector-register multiple. Already maximal.

### 2.2 lanes: fp32 ceiling and the 16-bit follow-up

`_vreg_lanes = 2048 // elem_bits` ⇒ fp32 = 64 lanes (the kernel's `VL`), 16-bit = 128. The fp32 arithmetic
(stats, inv-conv accumulate, gate backward, SiLU) therefore cannot be widened. The only remaining lane
widening is on the 16-bit staging path (`vld(..., dist="UNPK_B16")`, 64 half-words → a plain 16-bit `vld`
gives `bf16x128` plus `vcvt(part=0/1)`), worth an estimated **1–2%** (unverified estimate) for a rewrite of
~30 load sites; recorded as the follow-up, not shipped unvalidated.

## 3. Iteration log — candidate vs current best

Metric = `Task Duration` (`msopprof`, kernel scope, `T_op` = L1 + L2). "current best" = the deployed sha
`65c3133c`.

Per-launch pipe times at s96 (baseline, max across blocks over 3 captures):

| launch | Task Duration(us) | aiv | vec | scalar | mte2 | mte3 |
|---|---:|---:|---:|---:|---:|---:|
| L1 fused (48 blocks) | 10.13–10.84 | 9.55–10.26 | **6.23** | 2.56–3.15 | 1.86–2.12 | 0.73 |
| L2 ordered reduce (36 blocks) | 2.46–2.82 | 1.53–1.78 | 0.15 | 0.62–0.83 | 0.85–0.94 | 0.18 |

`aiv` ≈ wall − 1 µs in both launches: the ~1 µs launch/ramp floor is a third of L2's wall time.

| round | candidate | single optimisation point | s96 (us) | vs current best | L0 | outcome |
|---|---|---|---:|---:|---|---|
| 0 | `bwd_baseline` | **current best** | 13.201 | – | PASS (production gate) | reference |
| 1 | `bwd_r1_rc4` | rows per run RC 6 → 4 (72 blocks, 2 waves) | 17.271 | +31% | 9/11 (divisibility assert on seq 1/2) | rejected |
| 1 | `bwd_r1_rc8` | rows per run RC 6 → 8 | — | — | — | **blocked**: UB footprint ×1.1 exceeds 253952 B |
| 1 | (analysis) | launch-2 tiles 6 → 9 | — | — | — | **not possible**: needs a non-VL-multiple width (96) and 54 blocks |
| 1 | (analysis) | lanes 64 → 128 (fp32) | — | — | — | **not possible**: 64 = 2048-bit register / 32-bit element |
| 1 | (analysis) | threads widening | — | — | — | **not applicable**: no `T.Parallel` |
| 1 | (analysis) | unroll / tree-reduce L2's 48-row ascending sum | — | – | – | **contract-blocked**: the ascending-core order is the bitwise-determinism contract |

No valid branch improved on current best ⇒ `tuning_status = no_gain`, delivered file byte-identical.

## 4. Final summary

`perf_opt/EngramGateConvBwdOp.py` = the deployed sha `65c3133c…` verbatim.

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s96-bfloat16 | 12.736 | 12.966 | engram_bwd_r6_final_unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s64-float16 | 8.847 | 8.683 | engram_bwd_r6_final_unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s128-bfloat16 | 6.999 | 7.254 | engram_bwd_r6_final_unchanged |

`final_us` is the median of the two production runs of the **same** file; the baseline column is run-1.

### Targets

| target | result | met |
|---|---|---|
| s96 ≤ 11.8 | 12.966 (12.736 / 13.195) | ❌ — the gap is 1.2 µs (9%), i.e. larger than the run-to-run spread |
| 其余 shape 不回退 | identical file | ✅ |

Stop reason: `blocked` for this lever. Working backwards from the measurements: L1 (10.4 µs) is 80% of the
total and its `vec` is 6.23 µs = 12 rows × 0.52 µs; the row count is at the one-wave optimum and RC=8 is
UB-blocked, the lane width is the fp32 register width, and there is no `T.Parallel` to widen. The remaining
1.2 µs would have to come from *fewer instructions per element* (fusing passes, ILP on the accumulation
chains — which is a numerical-reassociation question, not bit-exact) or from removing one of the two
launches (cross-block reduction is not certified on this toolchain, recorded in `capability-gaps.md`).

## 5. Skill Retrospective

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP-engram-bwd-rc-ub-cap | D | The Engram backward's rows-per-run is jointly capped: RC=6 is the one-wave optimum (`ceil(288/56)=6`, 12 rows/block) **and** the largest that fits UB (RC=8 → 250368 B ×1.1 > 253952 B, build-refused). Any "widen rows" sweep must check the UB footprint first | §2.1 | `perf_opt/bwd_r1_rc8.py` (build error), `bwd_r1_rc4.py` | tilelang 0.1.15 |
| BP-bwd-vec-per-row-invariant | D | Per-row vector cost (0.52 µs here vs 0.50 µs in the forward) is invariant across two different 64-lane programs ⇒ it is set by the register width and the instruction count, so "widen lanes" cannot move it for fp32 | §2, fwd log §2.1 | `diagnose_bwd.py` | tilelang 0.1.15 |
| BP-launch-floor-1us | D | Each launch carries ~1 µs of ramp/dispatch on top of its `aiv` time (L2: wall 2.7 vs aiv 1.7). A two-launch operator has a ~2 µs floor that no per-launch tuning can remove | §3 launch table | `profiles/r1/bwd_baseline_s96_r*` | tilelang 0.1.15 |
| BP-reduce-order-is-contract | R | The launch-2 ascending-core summation is the bitwise-determinism contract, so the usual scalar-loop levers (unroll won't shorten a dependent-add chain; tree/pairwise changes the result) are contract-blocked, not toolchain-blocked — check the numeric contract before proposing a reduce rewrite | perf5 audit + §3 analysis | – | tilelang 0.1.15 |
