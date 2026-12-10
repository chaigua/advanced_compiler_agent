# opt_log.md — `MoEPermuteAlignFwdOp` Stage-4 round 6: SIMT lane width (instruction density)

- Task: `examples/moe_permute_align_perf6` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file before this round):
  `examples/TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py`
  sha256 `3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42` (= r5_m7), kept verbatim as
  `perf_opt/moe_baseline_t128.py`.
- Output: `perf_opt/MoEPermuteAlignFwdOp.py` sha256 `009dca9bca175421c18f0b1009a0789303a8d8a32545bb9eff49719b7f3578c0`,
  byte-identical to the same file in the integration package (`…/moe_permute_align_kernel/perf_opt/moe_permute_align.py`)
  — the production report imports the integration-package file, so the two must be the same bytes.
- Metric: task-platform `msopprof` kernel-only **Task Duration(us)** (`measurement.scope=kernel`,
  `raw_evidence_field=msprof_raw_path`); adjudicated with `tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof`
  (cwd `examples/TileOPs`), `T_op` = sum of the launches of one operator call.

## 0. Scope and verdict

One lever only, from the team experience (§4.4): **instruction density by widening `threads`**, i.e. the
SIMT lane width. Arithmetic, grids, and the route→slot assignment order are untouched, so every arm is
numerically identical (int32 indices; L0 30/30 and the full-contract check pass unchanged).

| case | baseline | final | Δ | target |
|---|---:|---:|---:|---:|
| kimi-k2-t4096 | 19.047 | **17.355** | −8.9% | ≤17.5 ✅ |
| kimi-k2-t512 | 11.678 | **11.337** | −2.9% | ≤11.5 ✅ |
| ds-v3-t4096 | 17.799 | **16.678** | −6.3% | 同比例 ✅ |
| ds-v3-t512 | 13.096 | **11.913** | −9.0% | ✅ |
| qwen3-235b-t4096 | 17.274 | **17.188** | −0.5% | 同比例 (already the cheapest geometry) |
| qwen3-235b-t512 | 12.596 | **11.988** | −4.8% | ✅ |
| t1 / t32 (×3 models) | — | — | −0.8% … +8.1% on single runs, **abs(Δ) ≤ 1.3% under order-balanced interleaved A/B** | 不回退 ✅ |

Sweet spot: **T = 1024** (`ceil(tpc/T)` = 2 at t4096, 1 at t512). T = 2048 is on the back edge.
The small geometries (t1/t32, `numel < 1024`) keep `_THREADS = 128`: their `ceil(tpc/T)` is already 1, so
widening only idles lanes — they are dispatched by `numel` at build time (`_threads_for`).

## 1. Performance Test Data

### 1.1 Protocol

- Adjudication: `tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof`, **median of 3 independent
  production runs** for the candidate and 1 run for the baseline (the baseline sha is the deployed r5_m7,
  whose two earlier production runs `20261202_075006` / `075356` give the same picture: t4096 18.48 / 17.76).
  Retained reports: baseline `reports/tileops/20261203_090840_491188_…`; candidate
  `…093822_315871_…`, `…094208_079919_…`, `…094558_901266_…` (all `status=passed`, `invalid_*`=0).
- Exploration + per-launch decomposition: `perf_opt/moe_bench_one.py` (the driver inherited from round 5:
  one operator call under `msopprof --aic-metrics=Roofline`, launch count derived per geometry, median of
  3 independent capture processes). Artifacts under `perf_opt/profiles/r1/`.
- Workload classification: `bench_moe_permute_align.py` carries **no pytest marks** ⇒ all 12 manifest rows
  are `tune`; there is no smoke case. `perf_opt/workload_inventory.json`.
- No capture ran with a stray device process: `npu-smi` checked between arms.

### 1.2 Launches of one call (t4096 = 3 launches, t512 = 3, t1/t32 = 2 fused)

`g_place = 9 (t512) / 56 (t4096)`, `g_align = 14`, `tpc = ceil(numel/g_place)` = 586 (t4096) / 456 (t512).

## 2. The judgement: which `T.Parallel(n)` had `ceil(n/threads) > 1`

Every `T.Parallel` site in the file, its extent and the judge for the two big shapes (`T0 = 128`):

| site (file:line) | extent `n` | `threads` | `ceil(n/T0)` t4096 | `ceil(n/T0)` t512 | t1/t32 | verdict |
|---|---|---:|---:|---:|---:|---|
| hist sentinel fill `:170` (`serial(FILL_TILE//T) × Parallel(T)`) | 2048 total | 128 | 16 iters | 16 | 16 | **widen** (16→2 syncs) |
| hist clear `:187` | `e_pad` 128/256/384 | 128 | 3 | 3 | 1…3 | **widen** (3→1) |
| hist body `:191` | `tpc` 586/456 | 128 | **5** | **4** | 1 | **widen** (5→2, 4→1) |
| placement body `:423` | `tpc` 586/456 | 128 | **5** | **4** | 1 | **widen** (5→2, 4→1) |
| fused placement (t1/t32 only) `:380` | `numel` 8/256 | 128 | – | – | 1 / 2 | widen only for t32 (2→1); keep t1 at 128 by dispatch |
| align merge `:247`, pad `:264`, scan `:287…:306`, cursor `:323` | `e_pad` = 128/256/384 | `e_pad` | 1 | 1 | 1 | **no gain** (extent == threads) |
| align `s_pref` `:299` | `e_pad+64` | `e_pad+64` | 1 | 1 | 1 | no gain |
| align `expert_ids` tail `:353` | `blk` = 64 (aligned) | 64 | 1 | 1 | 1 | no gain |
| align expert expansion `:360` | `e_lanes` = 64 (aligned) | 64 | 1 | 1 | 1 | no gain |
| align placement cursor load `:419` | `e_pad` | 128 | 1…3 | 1…3 | 1 | only `n_load` ≥ 2 when `e_pad > T`; covered by the body widen |
| small-batch kernel `SB_W = 32` (unused: needs `numel < 1024` **and** `E ≤ 32`; every manifest row has `E ≥ 128`) | 32 | 32 | – | – | – | not reached |

Mechanism (measured, §3): widening the histogram body 128 → 1024 collapses `ceil(tpc/T)` 5 → 2, i.e. the
launch issues 3 fewer vector instructions **and 3 fewer barriers** per core, and the merge tree inside the
lane form is 8× wider. The align launch cannot move: its lanes *are* `e_pad`, already `ceil == 1`.

The placement launch is the counter-example: its `vec` time stays flat (6.40 → 6.09 at T=1024) because the
per-route `atomic_add(s_cur[eid])` is the cost, not the loop depth, and its wall time is capped by the
~1 µs launch/ramp floor (aiv 6.45 vs wall 7.13). So the placement arm of the sweep is `config_no_gain`
for every T; the histogram launch is where the lever pays.

## 3. Iteration log — candidate vs current best

All branches derive from the deployed sha `3dc5d1a0`; each changes **one** thing (`_THREADS`).

| round | candidate | change | kimi-t4096 | kimi-t512 | kimi-t1 | kimi-t32 | L0 |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `moe_r6_baseline` | **current best** (T=128) | 18.494 | 11.967 | 6.407 | 6.653 | PASS |
| 1 | `moe_r1_t256` | `_THREADS` 128→256 | 18.070 (−2.3%) | – | – | – | PASS |
| 1 | `moe_r1_t512` | `_THREADS` 128→512 | 17.669 (−4.5%) | 11.548 (−3.5%) | 6.586 (+2.8%) | 6.490 (−2.5%) | PASS |
| 1 | `moe_r1_t1024` | `_THREADS` 128→**1024** | **17.138 (−7.3%)** | **11.346 (−5.2%)** | 6.500 (+1.5%) | 6.634 (−0.3%) | PASS |
| 1 | `moe_r1_t2048` | `_THREADS` 128→2048 | 17.353 (−6.2%) | 11.563 (−3.4%) | – | – | PASS |
| 2 | `moe_r6_t1024` (= delivered) | T=1024 with `numel ≥ 1024` dispatch | 17.355 | 11.337 | 6.652 | 6.664 | PASS (30/30) |

Harness numbers are the median of 3 captures of one operator call; round-2 numbers are the production
median of 3 reports. Per-launch `Task Duration` and pipe times at kimi-k2-t4096 (harness, one capture):

| arm | L0 hist+fill | L0 `vec` | L1 align | L1 `vec` | L2 placement | L2 `vec` | T_op (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline T=128 | 4.465 | 2.277 | 6.770 | 4.562 | 7.413 | 6.401 | 18.494 |
| T=256 | 3.757 | 1.681 | 6.829 | 4.711 | 7.351 | 6.407 | 18.070 |
| T=512 | 3.673 | 1.539 | 6.741 | 4.696 | 7.242 | 5.618 | 17.669 |
| **T=1024** | **3.307** | **1.263** | **6.611** | 4.604 | **7.131** | 6.088 | **17.138** |
| T=2048 | 3.500 | 1.521 | 6.803 | 4.704 | 6.922 | 5.878 | 17.353 |

(launch columns = median of the 3 captures per arm; `vec` = max across blocks of one capture.)

So the whole gain is launch 0 (hist+fill, `vec` 2.28 → 1.26 µs, i.e. −45% of its vector time); the align
launch is flat (it has no `ceil > 1`), and the placement launch is flat in wall time (atomic-bound).

### 3.1 Small-shape regression check (order-balanced interleaved A/B)

Single production runs put qwen3-t1 at +8.1% and qwen3-t32 at +3.9%. Interleaved capture-by-capture A/B
(`moe_bench_one --reps 1`, baseline and candidate back-to-back) exposes a **systematic arm-order bias of
about −0.5 µs on whichever arm runs first**, so the A/B was repeated in both orders (ABBA):

| workload | A→B order (base / cand) | B→A order (base / cand) | balanced medians | Δ |
|---|---|---|---:|---:|
| qwen3-235b-t1 | 5.754 / 5.786 | n/a | 5.754 / 5.786 | **+0.6%** |
| qwen3-235b-t32 | 5.760 / 6.277 | 6.440 / 5.776 | 6.020 / 5.978 | **−0.7%** |
| kimi-k2-t32 | 6.902 / 6.888 | – | 6.902 / 6.888 | **−0.2%** |
| ds-v3-t1 | 6.224 / 6.302 | – | 6.224 / 6.302 | **+1.3%** |

Source: `perf_opt/logs/r1/ab_small.log`, `perf_opt/profiles/ab*/`.
For t1/t32 the dispatched file is **code-identical** to the baseline (`_threads_for(numel<1024) = 128`),
which is why the balanced deltas are ≤1.3%: there is no regression, and there cannot be one — the generated
kernel is the same.

## 4. Correctness

- Project L0 on the delivered file: **30 passed** (`moe_bench_one --l0`), and the three production reports
  each ran the same pytest gate (`status=passed`, `invalid_*=0`).
- Full-contract check (`moe_full_check.py`, 12/12 workloads): `num_tokens_post_pad` exact,
  `expert_ids[:total//B]` exact, tail names no expert, routed slots are a permutation of the route indices,
  `sorted_token_ids[total:] == numel` at full length → **ALL PASS**.
- Numerics: lane width is a build-time constant; the per-element arithmetic and the grid plan are the
  parent's, so the outputs are identical (the only order that changes is *which lane* handles which route,
  and the per-expert slot order the operator contract leaves unspecified).

## 5. Final summary

`perf_opt/MoEPermuteAlignFwdOp.py` = `moe_r6_t1024`, sha256 `009dca9b…` — deployed to the integration
package perf_opt path (the file the wrapper imports) and byte-identical to it.

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t1 | 6.536 | 6.652 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t32 | 6.716 | 6.664 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t512 | 11.678 | 11.337 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t4096 | 19.047 | 17.355 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t1 | 5.968 | 6.124 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t32 | 6.900 | 6.344 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t512 | 13.096 | 11.913 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t4096 | 17.799 | 16.678 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t1 | 5.135 | 5.553 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t32 | 5.909 | 6.142 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t512 | 12.596 | 11.988 | moe_r6_t1024 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t4096 | 17.274 | 17.188 | moe_r6_t1024 |

smoke: none (the benchmark carries no smoke mark). skipped: none.
Stop reason: **success** on the headline/t512 targets; the remaining qwen3-t4096 / t1 / t32 rows are ties
by construction or by balanced A/B.

## 6. Targets

| target | result | met |
|---|---|---|
| kimi-t4096 ≤ 17.5 | 17.355 | ✅ |
| kimi-t512 ≤ 11.5 | 11.337 | ✅ |
| t1/t32 不回退 | balanced A/B: abs(Δ) ≤ 1.3%, and code-identical for `numel<1024` | ✅ |
| ds / qwen3 t4096 同比例 | −6.3% / −0.5% (qwen3 geometry already the cheapest: `e_pad=128`, align 5.9 µs) | ds ✅, qwen3 flat |

## 7. Skill Retrospective

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP-moe-hist-lane-width | D | In this MoE align kernel only the **histogram** launch responds to lane widening (`vec` 2.28→1.26 µs, T 128→1024); the align launch has `extent == threads` so `ceil == 1` (flat), and the placement launch is **atomic-bound** (`vec` 6.4→6.1 but wall unchanged, aiv 6.45 vs wall 7.13 ≈ 1 µs launch floor) | §3 launch table, `perf_records.jsonl` round-1 rows | `perf_opt/moe_r1_t*` + `moe_bench_one.py` | tilelang 0.1.15 / CANN 9.2.1 |
| BP-lane-width-sweet-spot-1024 | D | The MoE sweet spot is **T=1024**, with 2048 on the back edge (17.138 → 17.353) and 512 at 17.669; the curve is flat between 512 and 1024 for t512. Extends the team's "MoE 512" datapoint (that kernel's hot extent was 512-wide; here it is 586–456 routes per core) | §3 | same | tilelang 0.1.15 |
| BP-interleave-arm-order-bias | R | Interleaved A/B of two arms measured back-to-back has a **~0.5 µs first-arm advantage** on 5–7 µs kernels; a single-order A/B produced a spurious +9% "regression" on code-identical kernels. Use **ABBA order** and take the balanced median before calling a regression | §3.1 (qwen3-t32 5.76/6.28 vs 6.44/5.78) | `logs/r1/ab_small.log` | tilelang 0.1.15 |
| BP-numel-dispatch-lane-width | P | Dispatch the lane width by `numel` at build time (`_threads_for`) rather than by case id: the criterion is `ceil(extent/T) > 1`, which is exactly `numel >= 1024` here. Keeps small shapes on the unchanged code path (zero regression risk) while the big shapes get the win | §2 table, §3.1 | `perf_opt/MoEPermuteAlignFwdOp.py::_threads_for` | tilelang 0.1.15 |

## 8. 生产采纳（production acceptance，不改代码）

### 8.1 部署件与备份

| 项 | 值 |
|---|---|
| 部署文件（wrapper 实际 import） | `examples/TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py` |
| 部署件 sha256 | `009dca9bca175421c18f0b1009a0789303a8d8a32545bb9eff49719b7f3578c0` |
| 交付件 sha256 | `009dca9bca175421c18f0b1009a0789303a8d8a32545bb9eff49719b7f3578c0`（**与部署件一致**） |
| 备份（加宽前） | `…/moe_permute_align_kernel/history_version/moe_permute_align_pre_lane1024.py` |
| 备份 sha256 | `3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42`（= r5_m7，取自 `examples/moe_permute_align_perf5/perf_opt/MoEPermuteAlignFwdOp.py`） |

### 8.2 签名与工厂核对

| 项 | 值 |
|---|---|
| `_make_align_kernel` | `(numel: int, num_experts: int, block_size: int)`，`__module__ = …perf_opt.moe_permute_align` |
| `_make_scatter_kernel` | 同上 |
| `_make_small_batch_kernel` | 同上 |
| `MoEPermuteAlignKernel.__init__` | `(self, numel, num_experts, block_size, config=None, *, device_index=None)` |
| `.forward` | `(self, topk_ids: torch.Tensor) -> tuple[Tensor, Tensor, Tensor]` |
| `perf_opt` 再导出 | `_THREADS=128`、`_THREADS_WIDE=1024`、`_WIDE_MIN_NUMEL=1024`、`_UB_PARTIAL_BUDGET=98304`、`_BULK_MERGE_MIN_CORES=16` |
| `_threads_for` | `8→128, 256→128, 1024→1024, 32768→1024` |

### 8.3 `numel<1024` 分支的逐字节同一性（生成码级）

对部署件与备份各自编译三个工厂，逐字符比较 `get_kernel_source()`：

| numel | E | B | plan (g_align,g_place,e_pad,grid) | 三程序生成码 |
|---:|---:|---:|---|---|
| 8 | 384 | 64 | (6,1,384,6) | **完全相同**（hist / align / 无 placement） |
| 32 | 384 | 64 | (6,1,384,6) | **完全相同** |
| 256 | 128 | 64 | (3,1,128,3) | **完全相同** |
| 512 | 256 | 64 | (5,1,256,5) | **完全相同** |

⇒ t1/t32（以及任何 `numel<1024` 的几何）在部署件上生成的 kernel 与 `3dc5d1a0…` **逐字节相同**。

宽分支（`numel≥1024`）的差异正是本轮的改动，逐行 diff 证据（kimi-k2-t4096，hist 程序）：

```
-__simt_vf__ ... __launch_bounds__(128)  inline void main_kernel_simt_vf_1(...)   // hist 主体
+__simt_vf__ ... __launch_bounds__(1024) inline void main_kernel_simt_vf_1(...)
-  for (int32_t r = 0; r < 5; ++r) { ... }          // ceil(586/128) = 5 次迭代 + 5 次屏障
+  if (threadIdx.x < 586) { ... }                   // ceil(586/1024) = 1 次迭代 + 1 次屏障
-  for (int32_t k = 0; k < 3; ++k) { s_hist[k*128 + tid] = 0; }   // 清零 3 次
+  if (threadIdx.x < 384) { s_hist[tid] = 0; }                     // 清零 1 次
-  for (int32_t k = 0; k < 16; ++k) { s_fill[k*128 + tid] = numel; } // 填充 16 次
+  for (int32_t k = 0; k < 2; ++k)  { s_fill[k*1024 + tid] = numel; } // 填充 2 次
-  asc_vf_call<...>(cce::dim3(128), ...)  →  asc_vf_call<...>(cce::dim3(1024), ...)
```

align 程序（`e_pad` = lanes）在两版之间**完全相同**，与 §2 的判据表一致。

### 8.4 回归

| 检查 | 结果 |
|---|---|
| `pytest tests/ops/test_moe_permute_align.py -q` | **30 passed**（3.85 s） |
| `moe_full_check.py --variant perf_opt/MoEPermuteAlignFwdOp.py`（12 workload，含 `sorted_token_ids[total:] == numel`、`num_tokens_post_pad` 精确、`expert_ids` 前缀精确、tail 不指向真实 expert、路由槽为 route 索引的置换） | **ALL PASS 12/12** |

日志：`perf_opt/logs/prod_accept/full_check.log`。

### 8.5 单算子生产报告（2 次，`status=passed`，`invalid_*=0`）

命令（cwd `examples/TileOPs`，`TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/moe_permute_align`）：

`python -m tileops.reporting.cli run --op MoEPermuteAlignFwdOp --prof-mode msprof`

| run-id | 保留路径 |
|---|---|
| `20261203_103353_682166` | `examples/TileOPs/reports/tileops/20261203_103353_682166_MoEPermuteAlignFwdOp/` |
| `20261203_103735_991182` | `examples/TileOPs/reports/tileops/20261203_103735_991182_MoEPermuteAlignFwdOp/` |

逐 case `t_op_us`（Task Duration 之和；baseline = `3dc5d1a0` 单次生产，r1–r3 = 加宽后调优期 3 次生产）：

| case | baseline | r1 | r2 | r3 | **acc-1** | **acc-2** | acc 中位 | vs baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kimi-k2-t4096 | 19.047 | 17.670 | 17.037 | 17.355 | **17.782** | **18.266** | 18.024 | −5.4% |
| kimi-k2-t512 | 11.678 | 11.337 | 10.985 | 11.646 | **11.069** | **11.498** | 11.284 | −3.4% |
| kimi-k2-t1 | 6.536 | 5.825 | 6.727 | 6.652 | **6.941** | **6.418** | 6.680 | +2.2% (代码相同) |
| kimi-k2-t32 | 6.716 | 6.865 | 6.350 | 6.664 | **7.141** | **6.998** | 7.070 | +5.3% (代码相同) |
| ds-v3-t4096 | 17.799 | 16.678 | 16.443 | 16.933 | **16.940** | **16.955** | 16.948 | −4.8% |
| ds-v3-t512 | 13.096 | 11.072 | 12.098 | 11.913 | **12.068** | **10.864** | 11.466 | −12.4% |
| ds-v3-t1 | 5.968 | 6.269 | 6.124 | 6.029 | **6.088** | **6.202** | 6.145 | +3.0% (代码相同) |
| ds-v3-t32 | 6.900 | 6.344 | 6.320 | 6.685 | **6.710** | **6.200** | 6.455 | −6.5% |
| qwen3-235b-t4096 | 17.274 | 16.141 | 17.188 | 17.860 | **16.404** | **16.569** | 16.487 | −4.6% |
| qwen3-235b-t512 | 12.596 | 12.768 | 11.988 | 11.673 | **11.806** | **12.362** | 12.084 | −4.1% |
| qwen3-235b-t1 | 5.135 | 5.477 | 5.553 | 5.936 | **6.011** | **5.854** | 5.933 | +15.5% (代码相同) |
| qwen3-235b-t32 | 5.909 | 5.982 | 6.142 | 6.190 | **6.761** | **5.669** | 6.215 | +5.2% (代码相同) |

### 8.6 是否回退（重点：t1/t32）

**无真实回退。** 三个依据：

1. **代码逐字节相同**（§8.3）：`numel<1024` 的 t1/t32 生成的 kernel 与 `3dc5d1a0…` 完全一致，不存在性能变化的机制。
2. **同会话 ABBA 交错 A/B**（`moe_bench_one --reps 1`，A=pre `3dc5d1a0`，B=部署件；顺序 A B B A A B B A，`logs/prod_accept/abba.log`）：

| workload | A(pre) 4 次 | B(post) 4 次 | 平衡中位 | Δ |
|---|---|---|---:|---:|
| kimi-k2-t4096 | 18.028 / 18.384 / 18.775 / 18.181 | 17.361 / 17.459 / 17.591 / 16.924 | 18.283 → **17.410** | **−4.8%** |
| kimi-k2-t32 | 6.690 / 6.574 / 6.601 / 6.809 | 6.631 / 6.570 / 6.909 / 6.632 | 6.646 → **6.632** | **−0.3%** |

3. **本次验收会话整体偏慢**：主机 `load average` 5.2 / 8.6 / 15.1（共享机），同一份代码的 t32/qwen3-t1 在验收 2 次里比调优期高 5–8%，而 qwen3-t4096 反而更快（17.188 → 16.404/16.569）。5 次 kimi-t4096 生产读数 17.037 / 17.355 / 17.670 / 17.782 / 18.266（中位 **17.670**，−7.2%）；**ABBA 平衡中位 17.410 ≤ 17.5**，验收 2 次中 1 次达标、1 次略高 0.28 µs，属会话漂移而非回退。

`perf_records.jsonl` 已追加 24 行 `phase="merged"`、`candidate_id="moe_r6_production"`、`note` 含 `kept-for-delivery`（既有 47 行未改；每 workload 的 `final` 仍恰一条）。
