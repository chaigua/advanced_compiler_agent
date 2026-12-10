"""C75 against the repository's existing Ascend GQABwdOp on shared dense inputs."""

import math

import pytest

from benchmarks import api as bench
from tileops.attention import GQABwdOp, GQADenseBwdOp


def repository_baseline(case):
    """Adapt natural-log LSE and argument order; conversion is included in the timed call."""
    op = GQABwdOp(is_causal=case.arguments["is_causal"])

    def run(do, q, k, v, o, lse):
        return op(q, k, v, o, do, lse * math.log2(math.e))

    return run


@pytest.mark.parametrize("case", bench.cases(GQADenseBwdOp), ids=lambda case: case.id)
def test_gqa_dense_bwd_bench(case):
    op = GQADenseBwdOp(**case.arguments)
    bench.Runner(op, case).compare({"repository-baseline": repository_baseline(case)})
