from catlass_cppgen.kernel.gemm.gemm_base import GemmKernelBase


class BasicMatmulTlaVisitor(GemmKernelBase):

    _INCLUDES = [
        "catlass/arch/arch.hpp",
        "catlass/catlass.hpp",
        "catlass/epilogue/block/block_epilogue.hpp",
        "catlass/gemm/block/block_mmad.hpp",
        "catlass/gemm/block/block_swizzle.hpp",
        "catlass/gemm/dispatch_policy.hpp",
        "catlass/gemm/gemm_type.hpp",
        "catlass/gemm/kernel/basic_matmul_tla_visitor.hpp",
        "catlass/epilogue/fusion/fusion.hpp",
        "catlass/layout/layout.hpp",
        "tla/layout.hpp"
    ]
    _KERNEL_NAME = "basic_matmul_tla_visitor"
