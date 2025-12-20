# Kernel 基类 API (Python)

本节记录了 CATLASS 中 kernel 基类及其代码生成接口的 Python API，接口定义见 [`kernel_base.py`](../catlass_cppgen/kernel/kernel_base.py)。

---

## `KernelBase` 类

**该类是所有 kernel 定义以及代码生成的基类。**

### 主要方法

- `get_default_tile_shape(self) -> Tuple[GemmShape, GemmShape]`  
  *抽象方法。* 返回 kernel 的默认 L1 和 L0 tile 形状。

- `get_workspace_size(self) -> int`  
  返回 kernel 所需的工作区大小（默认 0）。

- `need_workspace(self) -> bool`  
  是否需要外部工作区（默认为 `False`）。

- `get_core_num(self) -> int`  
  返回 kernel 使用的核心数（默认 0）。

- `get_default_dispatch_policy_list(self) -> List[DispatchPolicy]`  
  获取默认的 dispatch_policy 列表。子类可以重写此方法以定义自己的默认 dispatch_policy 列表。如果子类不重写，默认返回空列表。

#### 调优接口

- `set_l1_tile_shape(self, l1_tile_shape: GemmShape)`  
  设置 L1 tile 形状。

- `set_l0_tile_shape(self, l0_tile_shape: GemmShape)`  
  设置 L0 tile 形状。

- `set_dispatch_policy(self, dispatch_policy: Union[DispatchPolicy, List[DispatchPolicy]])`  
  设置 dispatch policy。可以传入单个 policy 或 policy 列表。如果传入单个 policy，会自动转换为包含该 policy 的列表。

- `get_dispatch_policy(self) -> List[DispatchPolicy]`  
  获取 dispatch policy 列表。每个算子类（如 `BasicMatmulKernel`）可以定义自己的默认 dispatch_policy 列表，通过重写 `get_default_dispatch_policy_list()` 方法。
  
  如果未显式设置，会自动使用算子类定义的默认列表。列表的第一个元素 `[0]` 是默认策略。
  目前默认返回只包含一个 policy 的列表，但接口设计支持未来扩展为多个 policy。

- `set_block_scheduler(self, block_scheduler)`  
  设置 block scheduler（保留参数）。

- `tune(self, l1_tile_shape: Optional[GemmShape] = None, l0_tile_shape: Optional[GemmShape] = None, dispatch_policy: Optional[Union[DispatchPolicy, List[DispatchPolicy]]] = None, block_scheduler: Optional[BlockScheduler] = None)`  
  一次性调优 kernel 的 tile 形状和调度策略。所有参数均为可选，如果为 `None` 则使用当前值或默认值。

#### 特性支持查询

- `is_support(self, feature: str) -> bool`  
  查询该 kernel 是否支持某特性。

- `is_support_evg(self) -> bool`  
  查询该 kernel 是否支持 `evg` 特性。

- `is_support_hf32(self) -> bool`  
  查询该 kernel 是否支持 `hf32` 特性。

#### 代码生成与渲染

- `get_render_params(self) -> Dict[str, Any]`  
  *抽象方法。* 返回用于模板渲染的参数字典。

- `gen_includes(self) -> str`  
  生成 C++ 的 `#include` 文件头，根据 kernel 需求自动拉齐。

- `gen_kernel_name(self) -> str`  
  根据参数生成 kernel 的函数名。

- `gen_params_device(self, def_mode: bool = False) -> str`  
  生成 device 端函数参数列表，`def_mode=True` 用于函数定义，否则用于调用。

- `gen_kernel_template(self) -> str`  
  使用渲染参数填充 kernel 模板，生成核函数"核心代码块"。

- `gen_layout_template(self) -> str`  
  生成 layout 相关信息代码，包括 M, K, N 的定义和 layout tag 的创建。

- `codegen(self) -> str`  
  生成完整 C++ kernel，包括头文件、函数签名、参数、代码块与 kernel 启动。

---

## 示例：生成 Kernel 代码

### 简单用法（GEMM kernel 示例）

```python
from catlass_cppgen.kernel.gemm.basic_matmul import BasicMatmulKernel
from catlass_cppgen.kernel.gemm.gemm_base import GemmKernelBase
from catlass_cppgen.catlass.gemm_coord import GemmShape
from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.catlass.layout.layout import RowMajor
from catlass_cppgen.catlass.arch.arch import Arch

# 假设 BasicMatmulKernel 是 GemmKernelBase 的子类，已实现必备方法
gemm_kernel = BasicMatmulKernel(
    element_accumulator=DataType.FLOAT,
    element_A=DataType.FLOAT,
    element_B=DataType.FLOAT,
    element_C=DataType.FLOAT,
    element_Bias=DataType.FLOAT,
    layout_A=RowMajor((128, 256)),
    layout_B=RowMajor((256, 384)),
    layout_Bias=RowMajor((128, 384)),
    arch_tag=Arch.AtlasA2
)

# 优化 tile 形状
gemm_kernel.tune(
    l1_tile_shape=GemmShape(128, 256, 64),
    l0_tile_shape=GemmShape(128, 256, 64)
)

# 生成头文件
print("Includes:")
print(gemm_kernel.gen_includes())

# 生成核函数参数（定义模式）
print("Params (def_mode=True):")
print(gemm_kernel.gen_params_device(def_mode=True))

# 生成核函数参数（调用模式）
print("Params (def_mode=False):")
print(gemm_kernel.gen_params_device(def_mode=False))

# 生成核函数模板
print("Kernel Template:")
print(gemm_kernel.gen_kernel_template())

# 生成 layout 模板
print("Layout Template:")
print(gemm_kernel.gen_layout_template())

# 生成完整 kernel 代码
print("Full Kernel Code:")
print(gemm_kernel.codegen())
```

### 单元测试用例

`tests/op/test_gemm.py` 也提供了代码生成端到端的单元测试示例：

```python
import torch
from catlass_cppgen.op.gemm import Gemm
from catlass_cppgen.common.data_type import DataType
from catlass_cppgen.catlass.layout.layout import RowMajor
from catlass_cppgen.catlass.gemm_coord import GemmShape
from catlass_cppgen.catlass.arch.arch import Arch

def test_gemm_codegen():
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
```

---

## 说明

- 如需拓展 kernel 代码生成，继承 `KernelBase` 并实现 `get_render_params` 和 `get_default_tile_shape`。
- 子类需设置模板元字段（如 `_INCLUDES`, `_PARAMS_DEVICE`, `_KERNEL_TEMPLATE`）以适配专用 kernel。
- `codegen()` 方法整合所有渲染环节，一键输出最终 C++ kernel 源码。

更多细节与二次开发见 [`kernel_base.py`](../catlass_cppgen/kernel/kernel_base.py)。



