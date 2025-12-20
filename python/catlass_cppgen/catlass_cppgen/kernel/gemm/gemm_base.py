from typing import Any, Dict, Optional, Tuple

from catlass_cppgen.catlass.layout.layout import Layout
from catlass_cppgen.kernel.kernel_base import KernelBase
from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.catlass.arch.arch import Arch
from catlass_cppgen.catlass.gemm_coord import GemmCoord
from catlass_cppgen.catlass.gemm.dispatch_policy import (
    MmadAtlasA2Pingpong,
    MmadPingpong,
)


class GemmKernelBase(KernelBase):
    def __init__(
        self,
        element_accumulator: DataType,
        element_A: DataType,
        element_B: DataType,
        element_C: DataType,
        element_Bias: DataType,
        layout_A: Layout,
        layout_B: Layout,
        arch_tag: Arch,
        layout_Bias: Optional[Layout] = None,
        layout_C: Optional[Layout] = None,
        M: Optional[int] = None,
        K: Optional[int] = None,
        N: Optional[int] = None,
        *args, **kwargs
    ):
        self.element_A = element_A
        self.element_B = element_B
        self.element_Bias = element_Bias
        self.element_C = element_C
        self.layout_A = layout_A
        self.layout_B = layout_B
        self.layout_Bias = layout_Bias
        self.layout_C = layout_C
        self.element_accumulator = element_accumulator
        self.arch_tag = arch_tag
        self.M = M
        self.K = K
        self.N = N
        super().__init__(*args, **kwargs)

    def get_render_params(self, use_constexpr: bool = True) -> Dict[str, Any]:
        """获取渲染参数，包括动态生成的 dispatch_policy C++ 代码.
        
        :param use_constexpr: 当为 True 时，生成包含常量声明的完整代码块；当为 False 时，只生成 using 语句（使用变量名）
        :return: 渲染参数字典.
        :rtype: Dict[str, Any]
        """
        params = {
            "arch_tag": self.arch_tag,
            "l1_tile_shape": self.l1_tile_shape,
            "l0_tile_shape": self.l0_tile_shape,
            "l1_tile_shape_tla": self.l1_tile_shape.tla(),
            "l0_tile_shape_tla": self.l0_tile_shape.tla(),
            "element_A": self.element_A,
            "element_B": self.element_B,
            "element_Bias": self.element_Bias,
            "element_C": self.element_C,
            "layout_A": self.layout_A,
            "layout_B": self.layout_B,
            "layout_Bias": self.layout_Bias,
            "layout_C": self.layout_C,
            "M": self.M,
            "K": self.K,
            "N": self.N,
        }
        if params.get('element_Bias') is None:
            params['element_Bias'] = "void"
        
        # 处理 dispatch_policy
        assert len(self.dispatch_policy) > 0
        dispatch_policy = self.dispatch_policy[0]
        result = dispatch_policy.to_cpp(const_mode=True)

        if isinstance(result, tuple):
            const_decls, template_str = result
            params['constexpr_declarations'] = "\n".join([f"    {decl}" for decl in const_decls])
            params['dispatch_policy_template'] = f"{template_str}"
        else:
            params['constexpr_declarations'] = ""
            params['dispatch_policy_template'] = result
        
        return params
