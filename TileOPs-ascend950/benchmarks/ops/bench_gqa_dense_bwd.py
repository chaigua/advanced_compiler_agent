"""C75 against the repository's existing Ascend GQABwdOp on shared dense inputs."""

import math

import pytest
import torch

from benchmarks import api as bench
from tileops.attention import GQABwdOp, GQADenseBwdOp


def repository_baseline(case):
    """Adapt natural-log LSE and argument order; conversion is included in the timed call."""
    op = GQABwdOp(is_causal=case.arguments["is_causal"])

    def run(do, q, k, v, o, lse):
        return op(q, k, v, o, do, lse * math.log2(math.e))

    return run


def baseline_implementation(case):
    """Retain the existing long-MHA FP16 baseline as an unverified diagnostic."""
    w = case.workload
    reason = None
    if w.seq_len == 2048 and w.heads == w.heads_kv and w.dtype == torch.float16:
        reason = (
            "Existing GQABwdOp long-MHA FP16 can leave a nonzero first-row dQ: "
            "observed abs error 0.005744934 against a zero FP32 reference, atol 0.005; "
            "timing is diagnostic and has no correctness-backed ratio"
        )
    return bench.Implementation(repository_baseline(case), noncomparable_reason=reason)


@pytest.mark.parametrize("case", bench.cases(GQADenseBwdOp), ids=lambda case: case.id)
def test_gqa_dense_bwd_bench(case):
    op = GQADenseBwdOp(**case.arguments)
    bench.Runner(op, case).compare({"repository-baseline": baseline_implementation(case)})
