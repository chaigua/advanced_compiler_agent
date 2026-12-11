#!/usr/bin/env python3
"""Run on a GPU host with this checkout to export identical inputs and GPU outputs.

Store tensor payloads outside Git. The NPU checker accepts them with --gpu-data.
This script has not been executed on the NPU-only delivery host.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsa_delivery import ROOT, cases, optimized, seed, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch = setup("cuda")
    from workloads.device import set_run_device
    from workloads.numerics import compare_outputs

    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for case in cases():
        for repeat in range(3):
            case._release()
            torch.manual_seed(seed(case.id, repeat))
            set_run_device("cpu")
            inputs = tuple(t.contiguous() for t in case.inputs)
            device_inputs = tuple(t.to("cuda") for t in inputs)
            set_run_device("cuda")
            output = optimized(case)(*device_inputs)
            reference = case.reference(*device_inputs)
            compare_outputs(output, reference, case.workload.verification(*device_inputs))
            torch.cuda.synchronize()
            payload = {
                "case": case.id,
                "repeat": repeat,
                "seed": seed(case.id, repeat),
                "inputs": inputs,
                "outputs": tuple(t.cpu() for t in output),
            }
            path = args.output_dir / f"{case.id}-{repeat}.pt"
            torch.save(payload, path)
            records.append(
                {
                    "case": case.id,
                    "repeat": repeat,
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    meta = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "records": records,
    }
    (args.output_dir / "index.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
