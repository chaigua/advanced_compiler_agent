"""Complete new-repository manifest verification plus FP8 numerical regressions."""

import pytest
import torch
from fp8_delivery import baseline, cases, optimized, seed
from benchmarks.api import Implementation
from benchmarks.ascend.runner import benchmark_case
from tileops.attention import FP8LightningIndexerFwdOp


@pytest.mark.full
@pytest.mark.parametrize("case", cases(), ids=lambda c: c.id)
def test_manifest(case):
    torch.manual_seed(seed(case.id))
    try:
        benchmark_case(
            case,
            {
                "baseline": Implementation(baseline(case)),
                "optimized": Implementation(optimized(case)),
            },
            None,
            name=case.id,
            verify_only=True,
        )
    finally:
        case._release()


@pytest.mark.full
@pytest.mark.parametrize(
    "batch, keys, heads, groups, dim",
    [
        (1, 137, 10, 2, 64),
        (1, 137, 32, 1, 64),
        (1, 137, 64, 1, 128),
        (2, 385, 32, 1, 64),
        (2, 385, 64, 1, 128),
    ],
)
def test_small_normal_weights_and_mutable_windows(batch, keys, heads, groups, dim):
    queries = 4
    q = torch.full((batch, queries, heads, dim), 448.0).to(torch.float8_e4m3fn)
    k = torch.full((batch, keys, groups, dim), 448.0).to(torch.float8_e4m3fn)
    scales = torch.linspace(1e29, 1e30, batch * keys * groups).reshape(
        batch, keys, groups
    )
    weights = torch.full((queries, heads), 1.5 * torch.finfo(torch.float32).tiny)
    weights[:, heads // groups :] *= 2
    expected = ((448.0 * 448.0 * dim) * scales[:, None]) * weights.reshape(
        1, queries, 1, groups, heads // groups
    ).sum(-1)
    token = torch.arange(keys)[None, :]
    qs, ks, ws, sc = [t.to("npu") for t in (q, k, weights, scales)]
    starts, ends = (
        torch.empty(queries, device="npu", dtype=torch.int32) for _ in range(2)
    )
    clean_op = FP8LightningIndexerFwdOp(clean_logits=True)
    raw_op = FP8LightningIndexerFwdOp(clean_logits=False)
    for begin, end in [
        ([0, 3, keys - 20, 12], [keys, 3, keys - 6, 2]),
        ([71, 0, 5, keys - 1], [88, 1, 3, keys]),
    ]:
        ls, rs = [torch.tensor(x, dtype=torch.int32) for x in (begin, end)]
        starts.copy_(ls)
        ends.copy_(rs)
        mask = ((token >= ls[:, None]) & (token < rs[:, None]))[
            None, :, :, None
        ].expand_as(expected)
        clean = clean_op(qs, ks, ws, starts, ends, sc).cpu()
        raw = raw_op(qs, ks, ws, starts, ends, sc).cpu()
        assert torch.isneginf(clean[~mask]).all()
        torch.testing.assert_close(clean[mask], expected[mask], rtol=2e-5, atol=0)
        torch.testing.assert_close(raw[mask], clean[mask], rtol=0, atol=0)


@pytest.mark.full
def test_fp8_input_preservation_check():
    from workloads.numerics import _unchanged

    original = torch.tensor([0.0, 1.0, -2.0, float("nan")], device="npu").to(
        torch.float8_e4m3fn
    )
    changed = torch.tensor([0.0, 1.0, -3.0, float("nan")], device="npu").to(
        torch.float8_e4m3fn
    )
    assert _unchanged([original], [original.clone()])
    assert not _unchanged([original], [changed])
    assert not _unchanged([original], [original.float()])
