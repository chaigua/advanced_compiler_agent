"""Reproduce NSA delivery against the checked-out TileOPs-ascend950 source."""

import hashlib
import importlib.util
import sys
from pathlib import Path

DELIVERY = Path(__file__).resolve().parent
ROOT = DELIVERY.parents[1] / "TileOPs-ascend950"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def setup(device="npu"):
    from workloads.device import set_run_device

    set_run_device(device)
    import torch

    torch.set_num_threads(2)
    if device == "npu":
        import torch_npu  # noqa: F401 - register torch.npu before selecting the device

        torch.npu.set_device(0)
    return torch


def cases():
    from benchmarks.api import cases as load_cases

    return load_cases("NSACompressedVarlenFwdOp")


def seed(case_id, repeat=0):
    return int.from_bytes(
        hashlib.sha256(f"NSACompressedVarlenFwdOp::{case_id}::{repeat}".encode()).digest()[:4],
        "little",
    )


def baseline(case):
    from tileops.kernels.attention.call_spec import NSACall

    path = DELIVERY / "kernel/baseline.py"
    spec = importlib.util.spec_from_file_location("nsa_delivery_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Keep the snapshot byte-exact, without changing the live backend registry.
    source = path.read_text().rsplit('register_kernel_type("NSACompressedVarlenFwdOp"', 1)[0]
    exec(compile(source, str(path), "exec"), module.__dict__)
    import torch

    i, p = case._call.indices, case._call.params
    call = NSACall(
        batch=i["N"],
        c_seq_len=i["T_q"],
        heads=i["H"],
        heads_kv=i["H_kv"],
        dim=i["DK"],
        dim_v=i["DV"],
        chunk_num=i["C"],
        block_size=p["bs"],
        scale=p["scale"],
        dtype=getattr(torch, i["T"]),
        device=case.inputs[0].device,
    )
    return module.AscendNSACompressedFwdVarlenKernel(call)


def optimized(case):
    from tileops.attention import NSACompressedVarlenFwdOp

    return NSACompressedVarlenFwdOp(**case.arguments)
