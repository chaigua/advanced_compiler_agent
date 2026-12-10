"""MinP delivery helpers bound to this worktree's public TileOPs API."""
import hashlib
import os
import sys
import types
from pathlib import Path

DELIVERY = Path(__file__).resolve().parent
ROOT = DELIVERY.parents[1] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def reservation():
    from benchmarks.ascend import guard
    physical = int(os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0"))
    guard.LOCK_PATH = Path(f"/run/lock/ascend-npu/device-{physical}.lock")
    return guard.require_reservation()


def setup():
    reservation()
    import torch
    import torch_npu  # noqa: F401 - register torch.npu before device selection
    from workloads.device import set_run_device
    set_run_device("npu")
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    return torch


def cases():
    from benchmarks.api import cases as load_cases
    return load_cases("MinPMaskFwdOp")


def seed(case_id):
    return int.from_bytes(hashlib.sha256(f"MinPMaskFwdOp::{case_id}".encode()).digest()[:4], "little")


def gen_inputs(batch, vocab, dtype):
    from workloads.sampling import MinPMaskWorkload
    from workloads.workload_base import manifest_call
    return MinPMaskWorkload(manifest_call("MinPMaskFwdOp", {"T": str(dtype).split(".")[-1]}, B=batch, V=vocab)).gen_inputs()


def baseline(case):
    from tileops.kernels.sampling.call_spec import SamplingCall
    path = DELIVERY / "kernel/baseline.py"
    module = types.ModuleType("min_p_delivery_baseline")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    source = path.read_text().rsplit('register_kernel_type("MinPMaskFwdOp"', 1)[0]
    exec(compile(source, str(path), "exec"), module.__dict__)
    x = case.inputs[0]
    kernel = module.AscendMinPMaskKernel(SamplingCall(device=x.device, batch=x.shape[0], vocab=x.shape[1], dtype=x.dtype))
    return lambda logits, min_p: kernel(logits.contiguous(), min_p.contiguous())


def optimized():
    from tileops.sampling import MinPMaskFwdOp
    return MinPMaskFwdOp()
