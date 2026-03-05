# torch_catlass_dev 项目规范

本文档描述 **torch_catlass_dev** 的高级结构、目标、技术栈、架构与主要入口点，供代理与新贡献者在处理任务前快速理解上下文。

## 1. 项目定位与目标

- **torch_catlass_dev** 是 **catlass_test** 仓库下、基于 **3rdparty/catlass_priv** 中 **examples** 进行 **PyBind / Torch 封装** 后的交付产物。
- **目标**：将 catlass_priv 的 C++/AscendC 示例（如单核 SplitK 矩阵乘、分组 matmul、量化 matmul 等）封装为可被 Python/Torch 调用的算子库（shared_lib + python_extension），并提供配套 tests。

## 2. 与 3rdparty examples 的对应关系

**已封装 examples（有 kernel + wrapper + tests）：**

| 3rdparty/catlass_priv example | torch_catlass_dev 对应产物 |
|-------------------------------|----------------------------|
| `00_basic_matmul` | [shared_lib/.../basic_matmul.cpp](../shared_lib/src/kernels/basic_matmul.cpp) + wrapper + [tests/00_basic_matmul.py](../tests/00_basic_matmul.py) |
| `02_grouped_matmul_slice_m` | [shared_lib/.../grouped_matmul.cpp](../shared_lib/src/kernels/grouped_matmul.cpp) + wrapper + [tests/02_grouped_matmul_slice_m.py](../tests/02_grouped_matmul_slice_m.py) |
| `04_padding_matmul` | [shared_lib/.../padding_matmul.cpp](../shared_lib/src/kernels/padding_matmul.cpp) + wrapper + [tests/04_padding_matmul.py](../tests/04_padding_matmul.py) |
| `05_grouped_matmul_slice_k` | [shared_lib/.../grouped_matmul.cpp](../shared_lib/src/kernels/grouped_matmul.cpp) 等 + wrapper + [tests/05_grouped_matmul_slice_k.py](../tests/05_grouped_matmul_slice_k.py) |
| `06_optimized_matmul` | [shared_lib/.../optimized_matmul.cpp](../shared_lib/src/kernels/optimized_matmul.cpp) + wrapper + [tests/06_optimized_matmul.py](../tests/06_optimized_matmul.py) |
| `10_grouped_matmul_slice_m_per_token_dequant` | [shared_lib/.../grouped_matmul_slice_m_per_token_dequant.cpp](../shared_lib/src/kernels/grouped_matmul_slice_m_per_token_dequant.cpp) + wrapper + [tests/10_...py](../tests/10_grouped_matmul_slice_m_per_token_dequant.py) |
| `12_quant_matmul` | [shared_lib/.../quant_matmul.cpp](../shared_lib/src/kernels/quant_matmul.cpp) + wrapper + [tests/12_quant_matmul.py](../tests/12_quant_matmul.py) |
| `14_optimized_matmul_tla` | [shared_lib/.../optimized_matmul_tla.cpp](../shared_lib/src/kernels/optimized_matmul_tla.cpp) + wrapper + [tests/14_optimized_matmul_tla.py](../tests/14_optimized_matmul_tla.py) |
| `22_padding_splitk_matmul` | [shared_lib/.../padding_splitk_matmul.cpp](../shared_lib/src/kernels/padding_splitk_matmul.cpp) + wrapper + [tests/22_padding_splitk_matmul.py](../tests/22_padding_splitk_matmul.py) |
| `27_matmul_gelu` | [shared_lib/.../matmul_gelu.cpp](../shared_lib/src/kernels/matmul_gelu.cpp) + wrapper + [tests/27_matmul_gelu.py](../tests/27_matmul_gelu.py) |
| `28_matmul_swish` | [shared_lib/.../matmul_swish.cpp](../shared_lib/src/kernels/matmul_swish.cpp) + wrapper + [tests/28_matmul_swish.py](../tests/28_matmul_swish.py) |
| `34_single_core_splitk_matmul` | [shared_lib/.../single_core_splitk_matmul.cpp](../shared_lib/src/kernels/single_core_splitk_matmul.cpp) + wrapper + [tests/34_single_core_splitk_matmul.py](../tests/34_single_core_splitk_matmul.py) |
| `501_grouped_matmul_slice_m_dequant_moe_combine` | [shared_lib/.../grouped_matmul_dequant_moe_combine.cpp](../shared_lib/src/kernels/grouped_matmul_dequant_moe_combine.cpp) + wrapper + [tests/501_...py](../tests/501_grouped_matmul_slice_m_dequant_moe_combine.py) |
| `503_quant_grouped_matmul_slice_m_reducesum` | [shared_lib/.../quant_grouped_matmul_slice_m_reducesum.cpp](../shared_lib/src/kernels/quant_grouped_matmul_slice_m_reducesum.cpp) + wrapper + [tests/503_...py](../tests/503_quant_grouped_matmul_slice_m_reducesum.py) |
| `504_grouped_matmul_add_slice_k` | [shared_lib/.../grouped_matmul_add_slice_k.cpp](../shared_lib/src/kernels/grouped_matmul_add_slice_k.cpp) + wrapper + [tests/504_...py](../tests/504_grouped_matmul_add_slice_k.py) |
| `505_grouped_matmul_add_slice_m` | [shared_lib/.../grouped_matmul_add_slice_m.cpp](../shared_lib/src/kernels/grouped_matmul_add_slice_m.cpp) + wrapper + [tests/505_...py](../tests/505_grouped_matmul_add_slice_m.py) |
| `507_matmul_add` | [shared_lib/.../matmul_add.cpp](../shared_lib/src/kernels/matmul_add.cpp) + wrapper + [tests/507_matmul_add.py](../tests/507_matmul_add.py) |
| `508_optimized_matmul_add` | [shared_lib/.../optimized_matmul_add.cpp](../shared_lib/src/kernels/optimized_matmul_add.cpp) + wrapper + [tests/508_...py](../tests/508_optimized_matmul_add.py) |
| `509_w4a8_grouped_matmul_msd` / `510_...` | [shared_lib/.../w4a8_grouped_matmul_msd.cpp](../shared_lib/src/kernels/w4a8_grouped_matmul_msd.cpp) + wrapper + [tests/509_510_...py](../tests/509_510_w4a8_grouped_matmul_msd.py) |
| `511_w4a8_matmul_msd` | [shared_lib/.../w4a8_matmul_msd.cpp](../shared_lib/src/kernels/w4a8_matmul_msd.cpp) + wrapper + [tests/511_...py](../tests/511_w4a8_matmul_msd.py) |
| `512_w4a8_grouped_matmul_msd_per_channel` | [shared_lib/.../w4a8_grouped_matmul_per_channel_msd.cpp](../shared_lib/src/kernels/w4a8_grouped_matmul_per_channel_msd.cpp) + wrapper + [tests/512_...py](../tests/512_w4a8_grouped_matmul_per_channel.py) |
| `513_w4a8_matmul_msd_per_channel` | [shared_lib/.../w4a8_matmul_per_channel_msd.cpp](../shared_lib/src/kernels/w4a8_matmul_per_channel_msd.cpp) + wrapper + [tests/513_...py](../tests/513_w4a8_matmul_per_channel.py) |
| `514_quant_grouped_matmul_slice_m_reducesum_splice` | [shared_lib/.../quant_grouped_matmul_slice_m_reducesum_splice.cpp](../shared_lib/src/kernels/quant_grouped_matmul_slice_m_reducesum_splice.cpp) + wrapper + [tests/514_...py](../tests/514_quant_grouped_matmul_slice_m_reducesum_splice.py) |
| `17_gemv_aiv` | [shared_lib/.../gemv_aiv.cpp](../shared_lib/src/kernels/gemv_aiv.cpp) + wrapper + [tests/17_gemv_aiv.py](../tests/17_gemv_aiv.py) |

封装流程概括：

1. **Example**：独立可执行程序，含 host 初始化、设备内存、golden 比对等。
2. **shared_lib kernel**：抽出“算子实现”，统一通过 `KernelInfo` 等接口接收设备指针与维度；与 example 中的核心计算与 tile 配置保持一致。
3. **python_extension**：将 shared_lib 的 C++ 接口用 pybind11/torch 封装，处理 `at::Tensor` ↔ 设备指针与 dtype/trans 等。
4. **tests**：对应编号/名称的 Python 测试（如 `34_single_core_splitk_matmul.py`）验证端到端行为。

## 3. 目录结构与入口

```
torch_catlass_dev/
├── .codex/                    # 本规范与代理工作区
│   ├── environment.md        # 环境与构建命令
│   ├── SPEC.md               # 本文件
│   ├── docs/                 # 补充文档（如使用指南）
│   ├── tasks/                # 开放任务
│   ├── done/                 # 已完成任务（须先勾选任务内完成检查清单再移入）
│   └── failed/               # 失败/未完成任务（须在文件内填写失败原因后移入）
├── AGENTS.md                 # 代理手册
├── shared_lib/               # 算子共享库（kernel + host 入口）
│   ├── CMakeLists.txt        # 算子选择性编译等
│   ├── include/catlass_kernel.h
│   ├── src/
│   │   ├── common/           # kernel 侧公共头文件
│   │   └── kernels/          # 各算子 kernel 实现（.cpp）
│   └── README.md
├── python_extension/        # PyBind / Torch 扩展
│   ├── CMakeLists.txt
│   ├── setup.py / pyproject.toml
│   ├── src/
│   │   ├── bindings/         # pybind / torch 绑定
│   │   ├── include/wrapper/
│   │   └── wrapper/          # 各算子 wrapper（Tensor → KernelInfo → 调用 shared_lib）
│   └── README.md
└── tests/                   # Python 测试（与 example 编号/名称对应）
    ├── 00_basic_matmul.py
    ├── 34_single_core_splitk_matmul.py
    └── ...
```

- **构建入口**：在 **catlass_test 根目录** 执行单算子编译进行验证，例如 `bash build.sh priv -o "basic_matmul"`；全量或其它算子见 [.codex/environment.md](environment.md)。**执行任何 `build.sh` 前必须先按 [.codex/environment.md](environment.md) 第 2.1 节做环境准备**（若找不到 torch 则使用系统 Python `/usr/bin/python3`，并 source ascend-toolkit/set_env.sh），否则 CMake 可能找不到 Torch 导致构建失败。
- **算子注册**：`shared_lib/CMakeLists.txt` 中的 `OPERATOR_KERNEL_MAPPING` 决定哪些 kernel 被编译；新增算子需在此与 `python_extension`、`catlass_kernel.h` 中同步添加。

## 4. 技术栈

- **C++ / AscendC**：shared_lib 中的 kernel；依赖 catlass_priv 头与 CANN。
- **PyBind11**：Python 扩展绑定。
- **Torch / torch-npu**：Tensor 接口与 NPU 设备。
- **CMake**：shared_lib 与 python_extension 的构建由 catlass_priv 的 scripts 驱动。

## 5. 主要约定（供代理参考）

- 新增“从 example 到封装”的交付时，应同时考虑：**shared_lib kernel**、**python_extension wrapper**、**tests**、**README/文档** 的更新。
- 保持与对应 **catlass_priv example** 的算法与配置一致（如 tile shape、padding、数据类型）；差异应在文档或注释中说明。
- **shared_lib kernel 实现结构**：保留 KernelChooser 与 visit 类型分发结构，与现有 kernel 一致，便于扩展。约定与典型参考见 [.codex/docs/kernel_impl_guide.md](docs/kernel_impl_guide.md)（如 [matmul_swish.cpp](../shared_lib/src/kernels/matmul_swish.cpp)、[matmul_gelu.cpp](../shared_lib/src/kernels/matmul_gelu.cpp)）。
- 链接与引用请使用仓库内相对路径的 Markdown 链接（如 [`README.md`](../shared_lib/README.md)、[`.codex/docs/`](docs/)）。

随着仓库演进，请及时更新本规范。
