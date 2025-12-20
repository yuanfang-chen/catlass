import unittest
from catlass_cppgen.op.gemm import Gemm

from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.catlass.layout.layout import RowMajor
from catlass_cppgen.catlass.gemm_coord import GemmShape
from catlass_cppgen.catlass.arch.arch import Arch
import torch


class TestGemmCoord(unittest.TestCase):
    def test_gemm_codegen(self):
        a = torch.ones(128, 256)
        b = torch.ones(256, 384)

        gemm_plan = Gemm(atlas_arch=Arch.AtlasA2, element=DataType.FLOAT, layout=RowMajor)
        gemm_kernel = gemm_plan.get_kernels(A=a, B=b)[0]
        gemm_kernel.tune(GemmShape(128, 256, 64), GemmShape(128, 256, 64))
        # 生成头文件
        print("Includes:")
        print(gemm_kernel.gen_includes())
        
        # 生成核函数参数（定义模式）
        print("Params (def_mode=True):")
        print(gemm_kernel.gen_params_device(def_mode=True))
        
        # 生成核函数模板
        print("Kernel Template:")
        print(gemm_kernel.gen_kernel_template())
        
        # 生成 layout 模板
        print("Layout Template:")
        print(gemm_kernel.gen_layout_template())
        
        # 生成完整 kernel 代码
        print("Full Kernel Code:")
        print(gemm_kernel.codegen())


if __name__ == "__main__":
    unittest.main()
