"""Min-p semantics against an independent PyTorch reference."""

import pytest
import torch

from tileops.sampling import MinPMaskFwdOp
from min_p_delivery import gen_inputs


def min_p_mask_ref(logits, min_p):
    values = logits.float()
    threshold = values.amax(-1, keepdim=True) + min_p[:, None].log()
    return logits.masked_fill(values < threshold, -float("inf"))


def check_min_p(op, logits, min_p):
    storage = torch.int32 if logits.dtype == torch.float32 else torch.int16
    before, before_p = logits.clone(), min_p.clone()
    ref = min_p_mask_ref(logits, min_p)
    out = op(logits, min_p)
    assert out.shape == logits.shape and out.dtype == logits.dtype
    assert out.device == logits.device
    if out.numel():
        values = logits.float()
        threshold = values.amax(-1, keepdim=True) + min_p[:, None].log()
        near = (values - threshold).abs() <= 1e-4
        taken, kept = out != -float("inf"), ref != -float("inf")
        assert not ((taken ^ kept) & ~near).any(), "mask differs away from boundary"
        assert torch.equal(out.view(storage)[taken], logits.contiguous().view(storage)[taken]), (
            "retained storage bits changed"
        )
        # Compare keep masks for reporting: infinities and NaNs are checked above.
        assert out.data_ptr() != logits.data_ptr()
    assert torch.equal(logits.contiguous().view(storage), before.contiguous().view(storage))
    assert torch.equal(min_p, before_p)
    assert op.eval_roofline() == (
        2 * logits.numel() + 2 * logits.shape[0],
        2 * logits.numel() * logits.element_size() + 4 * logits.shape[0],
    )
    return out


@pytest.mark.parametrize("batch,vocab,dtype", [
    (1, 128256, torch.bfloat16), (1, 128256, torch.float32),
    (64, 128256, torch.bfloat16), (256, 128256, torch.float16),
    (256, 128256, torch.bfloat16), (128, 151936, torch.bfloat16),
    (17, 129280, torch.bfloat16), (100, 32000, torch.float16),
    (4, 513, torch.float16), (4, 513, torch.bfloat16), (4, 513, torch.float32),
])
def test_min_p_mask_fwd(batch, vocab, dtype):
    inputs = gen_inputs(batch, vocab, dtype)
    check_min_p(MinPMaskFwdOp(), *inputs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_min_p_mask_original_rows(dtype):
    inputs = gen_inputs(4, 32000, dtype)
    check_min_p(MinPMaskFwdOp(), *inputs)


@pytest.mark.parametrize("vocab", [32000, 512, 4099])
def test_min_p_mask_nonfinite(vocab):
    device = "npu"
    logits = torch.randn(5, vocab, device=device)
    logits[1] = -float("inf")
    logits[2, vocab // 2] = float("nan")
    logits[3, 0] = float("inf")
    min_p = torch.tensor([0.0, 0.5, 0.5, 0.5, 1.0], device=device)
    check_min_p(MinPMaskFwdOp(), logits, min_p)


@pytest.mark.parametrize(
    "dtype,storage,nan_bits,one_bits,negative_zero",
    [
        (torch.float16, torch.int16, 0x7C01, 0x3C00, -32768),
        (torch.bfloat16, torch.int16, 0x7F81, 0x3F80, -32768),
        (torch.float32, torch.int32, 0x7FA12345, 0x3F800000, -2147483648),
    ],
)
def test_min_p_mask_retained_bits(dtype, storage, nan_bits, one_bits, negative_zero):
    device = "npu"
    bits = torch.tensor(
        [[nan_bits, one_bits, negative_zero, 0], [one_bits, negative_zero, 0, one_bits]],
        dtype=storage,
        device=device,
    )
    logits = bits.view(dtype)
    min_p = torch.tensor([1.0, 0.0], device=device)
    out = check_min_p(MinPMaskFwdOp(), logits, min_p)
    assert torch.equal(out.view(storage), bits)


@pytest.mark.parametrize(
    "batch,vocab,dtype",
    [
        (8, 4099, torch.float16),
        (17, 8193, torch.float32),
        (64, 128257, torch.bfloat16),
        (65, 98305, torch.float16),
        (65, 131073, torch.bfloat16),
        (65, 513, torch.float32),
    ],
)
def test_min_p_mask_dispatch_tails_and_thresholds(batch, vocab, dtype):
    logits, min_p = gen_inputs(batch, vocab, dtype)
    logits[2, vocab // 2] = float("nan")
    logits[3] = -float("inf")
    logits[4, -1] = float("inf")
    min_p[5] = torch.nextafter(
        torch.tensor(0.0, device=min_p.device), torch.tensor(1.0, device=min_p.device)
    )
    check_min_p(MinPMaskFwdOp(), logits, min_p)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_min_p_mask_dynamic_empty_and_strided(dtype):
    op = MinPMaskFwdOp()
    device = "npu"
    check_min_p(
        op,
        torch.empty(0, 17, dtype=dtype, device=device),
        torch.empty(0, dtype=torch.float32, device=device),
    )
    logits, min_p = gen_inputs(4, 130, dtype)
    check_min_p(op, logits[:, 1::2], min_p)
    logits, min_p = gen_inputs(8, 257, dtype)
    check_min_p(op, logits[::2], min_p[::2])
