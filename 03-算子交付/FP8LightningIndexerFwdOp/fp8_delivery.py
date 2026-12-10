"""FP8 delivery adapters using this worktree's public Op and workloads."""

import functools
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parent
ROOT = DELIVERY.parents[1] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def setup():
    from workloads.device import set_run_device

    set_run_device("npu")
    import torch
    import torch_npu  # noqa: F401 -- registers torch.npu with backend autoload disabled

    torch.set_num_threads(2)
    torch.npu.set_device(0)
    return torch


def cases():
    from benchmarks.api import cases as load_cases

    return load_cases("FP8LightningIndexerFwdOp")


def seed(case_id):
    return int.from_bytes(
        hashlib.sha256(f"FP8LightningIndexerFwdOp::{case_id}".encode()).digest()[:4],
        "little",
    )


def optimized(case):
    from tileops.attention import FP8LightningIndexerFwdOp

    return FP8LightningIndexerFwdOp(**case.arguments)


@functools.lru_cache(maxsize=1)
def baseline_type():
    spec = importlib.util.spec_from_file_location(
        "fp8_delivery_baseline", DELIVERY / "kernel/baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.BaselineFP8LightningIndexerKernel


class OriginalInvocation:
    """Use the public forward body with the original 950 kernel at its interface slot."""

    def __init__(self, clean_logits):
        self.clean_logits = clean_logits
        self.entries = {}

    def kernel_for(self, interface, call):
        if call not in self.entries:
            self.entries[call] = baseline_type()(call)
        return self.entries[call]

    def __call__(self, *inputs):
        from tileops.attention import FP8LightningIndexerFwdOp

        return FP8LightningIndexerFwdOp.forward(self, *inputs)


def baseline(case):
    return OriginalInvocation(case.arguments.get("clean_logits", True))


def require_reservation():
    """Use the existing ownership check for this task's selected physical device."""
    from benchmarks.ascend import guard

    device = int(os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0"))
    guard.LOCK_PATH = Path(f"/run/lock/ascend-npu/device-{device}.lock")
    reservation = guard.require_reservation()
    if reservation.get("device", 0) != device:
        raise RuntimeError("Reservation belongs to a different physical device")
    return reservation
