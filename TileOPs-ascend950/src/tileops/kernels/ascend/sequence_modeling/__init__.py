"""Ascend kernels for sequence-modeling operators."""

from tileops.kernels.ascend.sequence_modeling import decode
from tileops.kernels.ascend.sequence_modeling.deltanet_decode import AscendDeltaNetDecodeKernel
from tileops.kernels.ascend.sequence_modeling.gate_conv_bwd import AscendEngramGateConvBwdKernel
from tileops.kernels.ascend.sequence_modeling.gate_conv_fwd import AscendEngramGateConvFwdKernel
from tileops.kernels.ascend.sequence_modeling.gla_chunk import AscendGLAChunkBwdKernel
from tileops.kernels.ascend.sequence_modeling.mhc_pre import AscendMHCPreKernel

__all__ = [
    "AscendDeltaNetDecodeKernel",
    "AscendEngramGateConvBwdKernel",
    "AscendEngramGateConvFwdKernel",
    "AscendGLAChunkBwdKernel",
    "AscendMHCPreKernel",
    "decode",
]
