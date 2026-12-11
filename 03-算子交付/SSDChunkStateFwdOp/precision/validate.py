"""Validate all six manifest workloads against the repository PyTorch reference."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import torch
    import torch_npu
    import tileops.ascend  # noqa: F401
    from benchmarks.ascend.guard import require_reservation
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest.plan import entry_plan
    from tileops.manifest.workload import instantiate
    from tileops.ops.mamba.ssd_chunk_state import SSDChunkStateFwdOp
    from workloads.device import set_run_device
    from workloads.mamba import SSDChunkStateFwdCall
    from workloads.numerics import compare_outputs

    reservation = require_reservation()
    set_run_device("npu")
    name = "SSDChunkStateFwdOp"
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    calls = [
        instantiate(plan, row, dtype_case)
        for row in load_workloads(name)
        for dtype_case in row.get("dtype_cases") or [{}]
    ]
    package = Path(__file__).resolve().parents[1]
    result = {
        "op": name,
        "tested_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=package.parents[1], text=True
        ).strip(),
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "reservation": reservation,
        "reference": "workloads.mamba.ssd_chunk_state_fwd_ref (FP32 PyTorch on NPU)",
        "criterion": "repository compare_outputs; abs(error) <= atol + rtol * abs(reference)",
        "tolerance_ratio": "max(abs(error) / (atol + rtol * abs(reference))) <= 1",
        "relative_error_floor": 1e-12,
        "gpu_comparison": {
            "status": "not_run",
            "reason": "Excluded from this validation scope",
        },
        "cases": [],
    }
    for call in calls:
        workload = SSDChunkStateFwdCall(call)
        op = SSDChunkStateFwdOp()
        record = {"case_id": call.case_id, "params": call.tensors, "runs": []}
        for seed in (1235, 1236, 1237):
            torch.manual_seed(seed)
            inputs = workload.gen_inputs()
            evidence = workload.verification(*inputs)
            with torch.no_grad():
                expected = workload.ref_program(*inputs)
                actual = op(*inputs)
                torch.npu.synchronize()
                finite = bool(torch.isfinite(actual).all().item()) and bool(
                    torch.isfinite(expected).all().item()
                )
                error = (actual - expected).abs()
                absolute = error.max().item()
                relative = (error / expected.abs().clamp_min(1e-12)).max().item()
                ratio = (
                    (error / (evidence.atol + evidence.rtol * expected.abs()))
                    .max()
                    .item()
                )
                status, detail = "passed", None
                try:
                    assert finite, "Output or reference contains a nonfinite value"
                    compare_outputs(actual, expected, evidence)
                except AssertionError as exc:
                    status, detail = "failed", str(exc)
            run = {
                "seed": seed,
                "status": status,
                "atol": evidence.atol,
                "rtol": evidence.rtol,
                "finite": finite,
                "max_abs_error": absolute,
                "max_relative_error": relative,
                "max_tolerance_ratio": ratio,
            }
            if detail is not None:
                run["detail"] = detail
            record["runs"].append(run)
            print(
                f"{call.case_id} seed={seed} {status} "
                f"max_abs={absolute:.8g} tolerance_ratio={ratio:.8g}",
                flush=True,
            )
            del inputs, actual, expected, error
        record["pass"] = all(r["status"] == "passed" for r in record["runs"])
        record["worst_abs_error"] = max(r["max_abs_error"] for r in record["runs"])
        record["worst_tolerance_ratio"] = max(
            r["max_tolerance_ratio"] for r in record["runs"]
        )
        result["cases"].append(record)
        with (args.output / "cases.jsonl").open("a") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    result["pass"] = all(c["pass"] for c in result["cases"])
    result["status"] = "passed" if result["pass"] else "failed"
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n"
    )
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
