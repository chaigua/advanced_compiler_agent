"""Public NSA regression coverage for the integrated output contract and dynamic paths."""

import pytest
import torch

from nsa_delivery import cases, optimized, seed
from workloads.numerics import compare_outputs


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("variant", ["normal", "zero-q", "strided"])
def test_manifest_outputs(index, variant):
    case = cases()[index]
    torch.manual_seed(seed(case.id))
    inputs = list(case.inputs)
    if variant == "zero-q":
        inputs[0] = torch.zeros_like(inputs[0])
    elif variant == "strided":
        for j in range(3):
            value = inputs[j]
            storage = torch.empty(
                (*value.shape[:-1], value.shape[-1] * 2),
                dtype=value.dtype,
                device=value.device,
            )
            view = storage[..., ::2]
            view.copy_(value)
            inputs[j] = view
    expected = case.reference(*inputs)
    actual = optimized(case)(*inputs)
    assert actual[1].shape == inputs[0].shape[:2]
    assert actual[1].dtype == inputs[0].dtype
    compare_outputs(actual, expected, case.workload.verification(*inputs))


def test_unused_ragged_chunks_do_not_propagate_nan():
    case = cases()[2]
    torch.manual_seed(seed(case.id))
    inputs = list(case.inputs)
    offsets, chunks = inputs[3].cpu().tolist(), inputs[4].cpu().tolist()
    for request, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        closed = (end - begin) // 32
        for payload in inputs[1:3]:
            payload[chunks[request] + closed : chunks[request + 1]].fill_(float("nan"))
    expected = case.reference(*inputs)
    actual = optimized(case)(*inputs)
    compare_outputs(actual, expected, case.workload.verification(*inputs))


@pytest.mark.parametrize(
    "lengths",
    [
        [0, 2048, 1024, 1024, 1024, 1024, 1024, 1024],
        [32, 2016, 1024, 1024, 1024, 1024, 1024, 1024],
        [8192, 0, 0, 0, 0, 0, 0, 0],
    ],
)
def test_runtime_boundaries_and_long_fallback(lengths):
    case = cases()[0]
    torch.manual_seed(seed(case.id))
    inputs = list(case.inputs)
    offsets = [0]
    chunks = [0]
    positions = []
    for i, length in enumerate(lengths):
        offsets.append(offsets[-1] + length)
        chunks.append(chunks[-1] + (length + 31) // 32)
        positions.extend((i, t) for t in range(length))
    inputs[3] = torch.tensor(offsets, device="npu", dtype=torch.int32)
    inputs[4] = torch.tensor(chunks, device="npu", dtype=torch.int32)
    inputs[5] = torch.tensor(positions, device="npu", dtype=torch.int32)
    expected = case.reference(*inputs)
    actual = optimized(case)(*inputs)
    compare_outputs(actual, expected, case.workload.verification(*inputs))
