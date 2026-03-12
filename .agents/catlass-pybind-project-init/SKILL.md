---
name: catlass-operator-project-init
description: 工程创建。创建算子工程。当需要新建 catlass 算子工程或初始化项目结构时使用。
---

# catlass 算子工程创建

## 已封装算子（catlass 主仓）

主仓当前封装以下四个算子，对应 shared_lib kernel、python_extension wrapper 及 tests/test_python_extension 下测试：

| 算子 | shared_lib 产物 | wrapper | 测试位置 |
|------|-----------------|---------|----------|
| basic_matmul | shared_lib/src/kernels/basic_matmul.cpp | wrapper/matmul（含 BasicMatmul） | tests/test_python_extension.py（如 test_basic_matmul_pybind） |
| conv_bias | shared_lib/src/kernels/conv_bias.cpp | wrapper/conv | tests/test_python_extension.py |
| grouped_matmul | shared_lib/src/kernels/grouped_matmul.cpp | wrapper/grouped_matmul | tests/test_python_extension.py（如 test_grouped_matmul_list_m / list_k） |
| optimized_matmul | shared_lib/src/kernels/optimized_matmul.cpp | wrapper/matmul（含 OptimizedMatmul） | tests/test_python_extension.py（如 test_optimized_matmul_pybind） |

封装流程概括：

1. **shared_lib kernel**：在 `shared_lib/src/kernels/` 实现算子，通过统一接口（如 KernelInfo）接收设备指针与维度，与 catlass example 的核心计算与 tile 配置保持一致。
2. **python_extension wrapper**：在 `src/wrapper/` 与 `src/include/wrapper/` 中实现各算子 wrapper，将 `at::Tensor` 转为设备指针与参数，调用 shared_lib 接口。
3. **bindings**：在 `src/bindings/pybind_bindings.cpp`（及可选 `torch_bindings.cpp`）中注册 Python/Torch 接口。
4. **tests**：在 `tests/test_python_extension.py` 中编写对应用例（继承 `TestCase`，NPU 上与标杆对比），验证端到端行为。

## 项目结构（catlass）

```
shared_lib/                     # 算子共享库（kernel + host 入口）
├── CMakeLists.txt              # 算子选择性编译等
├── include/
│   └── catlass_kernel.h        # 算子入口声明
├── src/
│   ├── common/                 # kernel 侧公共头文件
│   └── kernels/               # 各算子 kernel 实现（.cpp）
│       ├── basic_matmul.cpp
│       ├── conv_bias.cpp
│       ├── grouped_matmul.cpp
│       └── optimized_matmul.cpp
└── README.md

python_extension/
├── CMakeLists.txt
├── README.md
├── pyproject.toml
├── setup.py
├── src/
│   ├── bindings/
│   │   ├── pybind_bindings.cpp # pybind11 绑定（basic_matmul / grouped_matmul / optimized_matmul / conv_bias 等）
│   │   └── torch_bindings.cpp  # torch 绑定（可选）
│   ├── include/
│   │   └── wrapper/            # wrapper 头文件（matmul.h, grouped_matmul.h, conv.h 等）
│   └── wrapper/                # 算子 wrapper 实现（.cpp），调用 shared_lib 接口
│       ├── catlass_kernel_wrapper.cpp
│       ├── matmul.cpp
│       ├── grouped_matmul.cpp
│       └── conv.cpp
└── torch_catlass/
    └── __init__.py             # 包入口，用于打包

tests/
└── test_python_extension.py    # 上述四算子的 Python 测试（TestCase + assertRtolEqual + 标杆对比）
```

## 交付件

- **shared_lib**：算子 kernel 与 host 入口源码及构建配置，供 python_extension 链接或调用。
- **编译产物**（如 `output/python_extension/` 或等价输出目录）：
  - `torch_catlass-*.whl`：pybind 扩展的 wheel 包，用于 `pip install`。
  - （若编译 torch 扩展）`libcatlass_torch.so`：torch 动态库，需通过 `torch.ops.load_library(...)` 加载。
- **源码交付**：`shared_lib/`、`python_extension/` 中的 CMake/源码、`tests/` 下测试文件及文档。

## 算子注册与扩展

- 在 `shared_lib/include/catlass_kernel.h` 中声明新算子入口，在 `src/kernels/` 中新增对应 `.cpp`。若 `shared_lib/CMakeLists.txt` 使用 `file(GLOB ... kernels/*.cpp)` 则无需改 CMakeLists。
- 在 `python_extension` 的 `src/wrapper`、`src/include/wrapper`、`src/bindings` 及 `torch_catlass` 中同步添加对 shared_lib 的封装与导出。
- 在 `tests/test_python_extension.py` 中增加对应测试用例。
