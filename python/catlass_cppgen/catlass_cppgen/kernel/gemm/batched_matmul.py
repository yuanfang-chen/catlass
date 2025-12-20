from typing import Any, Dict, List, Optional, Tuple
from catlass_cppgen.kernel.gemm.gemm_base import GemmKernelBase
from catlass_cppgen.catlass.gemm_coord import GemmCoord, GemmShape
from catlass_cppgen.catlass.layout.layout import Layout
from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.common.typing import GM_ADDR
from catlass_cppgen.catlass.gemm.dispatch_policy import (
    MmadPingpong,
)


class BatchedMatmulKernel(GemmKernelBase):
    _INCLUDES = [
        "catlass/catlass.hpp",
        "catlass/arch/arch.hpp",
        "catlass/layout/layout.hpp",
        "catlass/status.hpp",

        "catlass/gemm/block/block_mmad.hpp",
        "catlass/gemm/block/block_swizzle.hpp",
        "catlass/gemm/dispatch_policy.hpp",
        "catlass/gemm/gemm_type.hpp",
        "catlass/gemm/device/device_gemm.hpp",
        "catlass/gemm_coord.hpp",
        "catlass/matrix_coord.hpp",
        
        "catlass/gemm/kernel/batched_matmul_tla.hpp",
    ]
    _KERNEL_NAME = "batched_matmul_kernel"
    _PARAMS_DEVICE = [
        (DataType.UINT32, "batchCount"),
        (GemmCoord, "problemShape"),
        (GM_ADDR, "deviceA"),
        (Layout, "layoutA"),
        (GM_ADDR, "deviceB"),
        (Layout, "layoutB"),
        (GM_ADDR, "deviceC"),
        (Layout, "layoutC"),
    ]
    _DISPATCH_POLICY = """\
    using ArchTag = {arch_tag};
{constexpr_declarations}
    using DispatchPolicy = {dispatch_policy_template};
"""
    _KERNEL_TEMPLATE = """\
    using L1TileShape = {l1_tile_shape_tla};
    using L0TileShape = {l0_tile_shape_tla};

    using ElementA = {element_A};
    using ElementB = {element_B};
    using ElementC = {element_C};
    using LayoutTagA = {layout_A};
    using LayoutTagB = {layout_B};
    using LayoutTagC = layout::RowMajor;
   
    using TileCopy = Gemm::Tile::PackedTileCopyTla<ArchTag, ElementA, LayoutTagA, ElementB, LayoutTagB, ElementC, LayoutTagC>;
    using BlockMmad = Gemm::Block::BlockMmadTla<DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB, ElementC, void, TileCopy>;
    using BlockEpilogue = void;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using GemmKernel = Gemm::Kernel::BatchedMatmulTla<BlockMmad, BlockEpilogue, BlockScheduler>;
"""
    _LAYOUT_TEMPLATE = """\
    uint32_t batchCount = {batchCount};
    uint32_t m = M;
    uint32_t k = K;
    uint32_t n = N;
    GemmCoord problemShape{{m, n, k}};
    // Define the layout of each matrix
    LayoutTagA tagA{{m, k}};
    LayoutTagB tagB{{k, n}};
    LayoutTagC tagC{{m, n}};
    auto layoutA = tla::MakeLayoutFromTag(tagA);
    auto layoutB = tla::MakeLayoutFromTag(tagB);
    auto layoutC = tla::MakeLayoutFromTag(tagC);
"""
    _ADDITIONAL_DEFINITIONS_TEMPLATE = """\
    int64_t strideA = m * k;
    int64_t strideB = k * n;
    int64_t strideC = m * n;
"""
    # 定义在哪些参数后插入什么参数
    _PARAMS_INSERTIONS = {
        "layoutA": "strideA",
        "layoutB": "strideB",
        "layoutC": "strideC",
    }

    def __init__(self, batchCount: Optional[int] = None, **kwargs):
        """初始化 BatchedMatmulKernel.
        
        :param batchCount: 批处理数量，如果为 None 则使用默认值 1
        :param kwargs: 传递给父类的其他参数，包括 M, K, N 等
        """
        super().__init__(**kwargs)
        self.batchCount = batchCount if batchCount is not None else 1
        self.strideA = self.M * self.K
        self.strideB = self.K * self.N
        self.strideC = self.M * self.N

    def get_render_params(self, use_constexpr: bool = True) -> Dict[str, Any]:
        """获取渲染参数，包括动态生成的 dispatch_policy C++ 代码.
        
        :param use_constexpr: 当为 True 时，生成包含常量声明的完整代码块；当为 False 时，只生成 using 语句（使用变量名）
        :return: 渲染参数字典.
        :rtype: Dict[str, Any]
        """
        params = super().get_render_params(use_constexpr)
        params['batchCount'] = self.batchCount
        return params
        
    def get_default_tile_shape(self) -> Tuple[GemmShape, GemmShape]:
        element_max_size = max(
            self.element_A.data_size(),
            self.element_B.data_size(),
            self.element_C.data_size(),
        )
        return GemmShape(16, 16, 64), GemmShape(16, 16, 64)
    
    def get_default_dispatch_policy_list(self) -> List:
        """获取 BatchedMatmulKernel 的默认 dispatch_policy 列表.
        
        :return: 包含默认 dispatch_policy 的列表，列表的第一个元素 [0] 是默认策略.
        :rtype: List
        """
        return [MmadPingpong(arch_tag=self.arch_tag, enable_unit_flag=True)]