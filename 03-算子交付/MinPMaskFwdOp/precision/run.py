"""Record the user's exclusion of a fresh GPU-NPU precision comparison."""
import argparse
import json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=Path(__file__).with_name("status.json"))
args = parser.parse_args()
args.output.write_text(json.dumps({
    "status": "not_requested", "gpu_npu_comparison_performed": False,
    "reason": "User requested published official H200 performance references and excluded a fresh GPU-NPU correctness/precision comparison.",
    "npu_correctness_evidence": "../tests/ and ../evidence/correctness.json",
    "official_h200_reference": "../perf/h200_reference.json"
}, indent=2) + "\n")
print("GPU-NPU precision comparison: not requested; status recorded.")
