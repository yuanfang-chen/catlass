from catlass_cppgen.op.op import OperationBase
from typing import List, Type, Union, Optional, Tuple
from catlass_cppgen.common.typing import SupportedDataType, SupportedTensor
from logging import Logger

from catlass_cppgen.catlass.layout.layout import Layout, RowMajor
from catlass_cppgen.common.data_type import get_default_accumulator
from catlass_cppgen.kernel.gemm.basic_matmul import BasicMatmulKernel
from catlass_cppgen.kernel.gemm.batched_matmul import BatchedMatmulKernel
from catlass_cppgen.catlass.arch.arch import Arch
from catlass_cppgen.kernel.gemm.gemm_base import GemmKernelBase


class Gemm(OperationBase):
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.0,
        element_accumulator: Optional[SupportedDataType] = None,
        element: Optional[SupportedDataType] = None,
        layout: Optional[Type[Layout]] = None,
        element_A: Optional[SupportedDataType] = None,
        element_B: Optional[SupportedDataType] = None,
        element_Bias: Optional[SupportedDataType] = None,
        element_C: Optional[SupportedDataType] = None,
        layout_A: Optional[Type[Layout]] = None,
        layout_B: Optional[Type[Layout]] = None,
        layout_Bias: Optional[Type[Layout]] = None,
        epilogue=None,
        atlas_arch: Optional[Arch] = None,
    ):
        assert element is not None or all(
            [element_A, element_B, element_C]
        )
        # 如果不提供统一的 layout，layout_A和layout_B必须同时提供
        assert layout is not None or all([layout_A, layout_B])
        self.element_A = element_A or element
        self.element_B = element_B or element
        self.element_Bias = element_Bias
        self.element_C = element_C or element
        assert element_accumulator is not None or all([self.element_A, self.element_B])
        self.element_accumulator = element_accumulator or get_default_accumulator(
            self.element_A, self.element_B
        )
        self.layout_A = layout_A or layout
        self.layout_B = layout_B or layout
        # layout_Bias不提供则为 None
        self.layout_Bias = layout_Bias
        # layout_C 固定为 RowMajor
        self.layout_C = RowMajor
        self.atlas_arch = atlas_arch
        self.alpha = alpha
        self.beta = beta

    def can_implement(self)->bool:
        return self.alpha == 1.0 and self.beta in [0.0, 1.0]

    def get_kernels(
        self,
        A: Optional[SupportedTensor] = None,
        B: Optional[SupportedTensor] = None,
        Bias: Optional[SupportedTensor] = None,
        C: Optional[SupportedTensor] = None,
    ) -> List[GemmKernelBase]:
        is_batched = len(A.shape) == 3 and len(B.shape) == 3
        
        # 提取 M, K, N
        if is_batched:
            assert A.shape[0] == B.shape[0]
            batch_count = A.shape[0]
            M = A.shape[1]
            K = A.shape[2]
            N = B.shape[2]
        else:
            M = A.shape[0]
            K = A.shape[1]
            N = B.shape[1]
        
        params = {
            "A": A,
            "B": B,
            "Bias": Bias,
            "C": C,
            "element_accumulator": self.element_accumulator,
            "element_A": self.element_A,
            "element_B": self.element_B,
            "element_Bias": self.element_Bias,
            "element_C": self.element_C,
            "layout_A": self.layout_A,
            "layout_B": self.layout_B,
            "layout_Bias": self.layout_Bias,
            "layout_C": self.layout_C,
            "arch_tag": self.atlas_arch,
            "M": M,
            "K": K,
            "N": N,
            "batchCount": batch_count if is_batched else None,
        }
        
        if is_batched:
            return [BatchedMatmulKernel(**params)]
        else:
            if self.alpha == 1.0 and self.beta == 0.0:
                if self.element_Bias is not None:
                    pass
                return [BasicMatmulKernel(**params)]
            elif self.alpha == 1.0 and self.beta == 1.0:
                pass

    def run(self, A, B, Bias, C):
        pass
