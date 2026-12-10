#!/usr/bin/env python3
"""Record three NPU-vs-repository-reference precision runs; optional frozen GPU outputs.

Public nightly summaries do not include GPU output tensors. A GPU tensor export
must come from the same serialized inputs before cross-device comparison can pass.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsa_delivery import cases, optimized, seed, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-data", type=Path, help="directory produced by gpu_export.py")
    args = parser.parse_args()
    torch = setup()
    from workloads.numerics import compare_outputs

    results = []
    for case in cases():
        for repeat in range(3):
            case._release()
            torch.manual_seed(seed(case.id, repeat))
            gpu_reference = None
            if args.gpu_data is not None:
                payload = torch.load(
                    args.gpu_data / f"{case.id}-{repeat}.pt", map_location="cpu", weights_only=True
                )
                if payload["case"] != case.id or payload["repeat"] != repeat:
                    raise ValueError("GPU payload case/repeat mismatch")
                inputs = tuple(t.to("npu") for t in payload["inputs"])
                gpu_reference = tuple(t.to("npu") for t in payload["outputs"])
            else:
                inputs = case.inputs
            expected = case.reference(*inputs)
            actual = optimized(case)(*inputs)
            compare_outputs(actual, expected, case.workload.verification(*inputs))
            if gpu_reference is not None:
                compare_outputs(actual, gpu_reference, case.workload.verification(*inputs))
                expected = gpu_reference
            metrics = []
            for got, ref in zip(actual, expected):
                a, b = (
                    got.float().cpu().flatten().double(),
                    ref.float().cpu().flatten().double(),
                )
                metrics.append(
                    {
                        "max_abs_error": (a - b).abs().max().item(),
                        "relative_l2_error": ((a - b).norm() / b.norm().clamp_min(1e-30)).item(),
                        "cosine_similarity": torch.nn.functional.cosine_similarity(
                            a, b, dim=0
                        ).item(),
                    }
                )
            results.append(
                {
                    "case": case.id,
                    "repeat": repeat,
                    "seed": seed(case.id, repeat),
                    "reference": "frozen GPU outputs"
                    if gpu_reference is not None
                    else "repository PyTorch workload on NPU",
                    "passed": True,
                    "outputs": metrics,
                }
            )
    result = {
        "npu_reference_pass": True,
        "gpu_cross_device_pass": args.gpu_data is not None,
        "gpu_cross_device_reason": None
        if args.gpu_data is not None
        else "Upstream summaries contain no tensors for an identical-input comparison.",
        "repeats_per_case": 3,
        "records": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "npu_reference_pass": True,
                "records": len(results),
                "gpu_cross_device_pass": args.gpu_data is not None,
            }
        )
    )
    return 0 if args.gpu_data is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
