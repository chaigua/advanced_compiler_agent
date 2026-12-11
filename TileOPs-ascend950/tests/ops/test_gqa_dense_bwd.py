import pytest
import torch

from tests.workload_test_base import TestBase
from tileops.attention import GQADenseBwdOp
from tileops.manifest import load_adts, load_manifest, load_workloads
from tileops.manifest.plan import entry_plan
from tileops.manifest.workload import instantiate
from workloads.attention.gqa.dense_bwd import GQADenseBwdCall, GQADenseBwdWorkload


class DenseBwdCase(GQADenseBwdCall, TestBase):
    pass


class DenseBwdSmoke(GQADenseBwdWorkload, TestBase):
    pass


def _calls():
    name = "GQADenseBwdOp"
    plan = entry_plan(name, load_manifest()[name], load_adts(), resolve=False)
    return [
        pytest.param(
            instantiate(plan, row, dtype),
            marks=pytest.mark.smoke if row["label"] == "llama-8b-short" else pytest.mark.full,
        )
        for row in load_workloads(name)
        for dtype in row["dtype_cases"]
    ]


@pytest.mark.parametrize("call", _calls(), ids=lambda call: call.case_id)
def test_gqa_dense_bwd(call):
    workload = DenseBwdCase(call)
    workload.check(GQADenseBwdOp(**workload.arguments()), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dim,dtype,causal,softcap,left",
    [
        (64, torch.bfloat16, True, None, -1),
        (24, torch.float16, False, 2.0, 11),
        (64, torch.bfloat16, True, None, 32),
        (64, torch.float16, True, 3.0, -1),
    ],
)
def test_gqa_dense_bwd_irregular(dim, dtype, causal, softcap, left):
    workload = DenseBwdSmoke(
        2, 4, 2, 73, dim, causal, dtype, window_size_left=left, sm_scale=0.15, softcap=softcap
    )
    op = GQADenseBwdOp(causal, left, -1, 0.15, softcap)
    inputs = workload.gen_inputs()
    workload.check(op, *inputs)
    # Empty attention rows contribute no gradients, including the padded path.
    empty = (*inputs[:-1], torch.full_like(inputs[-1], float("-inf")))
    for output in op(*empty):
        assert torch.count_nonzero(output).item() == 0
