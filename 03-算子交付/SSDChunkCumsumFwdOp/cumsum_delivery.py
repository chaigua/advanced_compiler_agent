"""Load this checkout and its frozen pre-migration Cumsum baseline."""

import hashlib
import importlib.util
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parent
ROOT = DELIVERY.parents[1] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def setup():
    import torch
    import torch_npu  # noqa: F401 -- register the NPU runtime
    from workloads.device import set_run_device

    import tileops.ascend  # noqa: F401 -- load the Ascend backend

    torch.npu.set_device(0)
    torch.set_num_threads(2)
    set_run_device("npu")
    return torch


def seed(case_id):
    return int.from_bytes(
        hashlib.sha256(f"SSDChunkCumsumFwdOp::{case_id}".encode()).digest()[:4], "little"
    )


def cases():
    from benchmarks.api import cases as manifest_cases

    return manifest_cases("SSDChunkCumsumFwdOp")


def optimized(case):
    from tileops.ops.mamba.ssd_chunk_cumsum import SSDChunkCumsumFwdOp

    return SSDChunkCumsumFwdOp(**case.arguments)


def baseline(case):
    spec = importlib.util.spec_from_file_location(
        "cumsum_frozen_baseline", DELIVERY / "kernel/baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    op = optimized(case)
    dt, A, bias = case.inputs
    batch, length, heads = dt.shape
    run = module._cumsum(
        batch,
        length,
        heads,
        op.chunk_len,
        str(op.out_dtype).split(".")[-1],
        bias is not None,
        op.dt_softplus,
        op.dt_min,
        op.dt_max,
    )

    # Warm the same public Op to bind its per-instance kernel before measurement.
    # Replace only that instance with the frozen factory and original forward.
    op(*case.inputs)
    kernels = list(op.iter_kernels())
    assert len(kernels) == 1
    kernel = kernels[0]
    kernel._run = run
    kernel.forward = module.AscendSSDChunkCumsumKernel.forward.__get__(kernel)
    return op
