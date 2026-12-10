# 测试与基准

- 正确性用例：`test_paged_kv_cache_write.py`，来自 `tests/ops/test_paged_kv_cache_write.py`（生产报告实际运行的版本）
- 基准用例：`benchmark/bench_paged_cache_write.py`，来自 `benchmarks/ops/bench_paged_cache_write.py`
- 复现（需要独占 950PR 卡；行前先 `npu-smi info` 确认空卡）：

```bash
cd tilelang-mlir-ascend-950/examples/TileOPs
export PYTHONPATH=$PWD:$PYTHONPATH
export ASCEND_RT_VISIBLE_DEVICES=0
python -m pytest tests/ops/test_paged_kv_cache_write.py -q
python -m pytest benchmarks/ops/bench_paged_cache_write.py -q -m "not smoke"
```

> 注：`test_engram.py` / `test_mamba.py` / `test_sampling.py` 覆盖同族多个算子；
> 本目录的用例数按生产报告的实际收集数记录在 `MANIFEST.yaml`。
