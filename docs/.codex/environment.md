# torch_catlass_dev 执行环境

本文档描述为 **torch_catlass_dev**（catlass_test 的 PyBind/Torch 封装产物）准备开发与构建环境所需的确切命令与先决条件。代理在执行任务前应确保环境已按此文档就绪。

## 1. 先决条件

- **CANN**：华为 Ascend CANN 工具链（含 NPU 驱动、ACL、AscendC 编译器），版本与目标芯片匹配。
- **Bash**：构建脚本依赖 `bash`。
- **CMake**：由 catlass_priv 构建系统使用，版本需满足 3rdparty 要求。
- **Python**：用于运行 tests 与安装 wheel，建议 3.8+；需与后续 `torch`、`torch-npu` 兼容。

## 2. 环境准备步骤

以下命令均在 **catlass_test 仓库根目录**（即包含 `build.sh`、`3rdparty/`、`torch_catlass_dev/` 的目录）下执行。

### 2.1 构建前环境准备（执行 build 前必做）

> **【代理必读】** 凡在本仓库执行 `build.sh`（单算子或全量编译），**必须先**在本终端会话中完成本节下述步骤，**再**执行 `build.sh`。若跳过本步骤直接运行 `build.sh`，可能出现 **CMake 找不到 Torch**（`Could not find a package configuration file provided by "Torch"`）的构建失败。代理手册中对应约定见 [AGENTS.md](../AGENTS.md) 第 8.1 节。

构建脚本会通过 CMake 查找 Python 与 Torch。**在运行任何 `build.sh` 之前**请按顺序执行：

1. **确保使用带 Torch 的 Python**：若当前默认 `python3` 无法 `import torch`（例如执行 `python3 -c "import torch"` 报错 `ModuleNotFoundError: No module named 'torch'`），应改用**系统 Python** 以使 CMake 能找到 Torch：
   - 在当次终端会话中执行：`export PATH="/usr/bin:$PATH"`，使 `python3` 指向 `/usr/bin/python3`；  
   - 或在本机已为 `/usr/bin/python3` 安装好 `torch` 的前提下，直接使用 `/usr/bin/python3` 作为构建用 Python（由 CMake 通过环境或 `-DPython3_EXECUTABLE=/usr/bin/python3` 等指定，按实际构建脚本支持为准）。
2. **加载 Ascend 环境**：执行  
   `source /home/niyuhao/Ascend/8.3.RC1/ascend-toolkit/set_env.sh`  
   （路径请按本机实际 CANN 安装目录调整。）

完成以上步骤后，再执行构建命令。

**CANN 路径说明**：本机优先使用 `/home/niyuhao/Ascend/8.3.RC1/ascend-toolkit/set_env.sh`；若无则按实际安装使用 `/usr/local/Ascend/cann/ascend-toolkit/set_env.sh` 或 `/usr/local/Ascend/cann-8.5.0/ascend-toolkit/set_env.sh` 等。

**一键示例（在 catlass_test 根目录，逐行执行）：**

```bash
# 若当前 python3 找不到 torch，改用系统 Python（使 which python3 指向 /usr/bin/python3）
python3 -c "import torch" 2>/dev/null || export PATH="/usr/bin:$PATH"

# 加载 Ascend 环境（本机优先）
source /home/niyuhao/Ascend/8.3.RC1/ascend-toolkit/set_env.sh
# 若无上述路径，再使用： source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh

# 可选：确认 python3 能 import torch
# which python3 && python3 -c "import torch; print(torch.utils.cmake_prefix_path)"

# 再进行单算子或全量编译
bash build.sh priv -o "basic_matmul"
```

**构建失败时（代理必读）：** 若**已经执行过** `build.sh` 但报错为 **「Could not find a package configuration file provided by "Torch"」** 或 **「Could not find Torch」**，且本次会话**尚未**按本节做过环境准备，则代理**必须先**在同一终端按本节完成环境准备（**使用系统 Python `/usr/bin/python3`**：执行 `export PATH="/usr/bin:$PATH"`，并执行 `source <CANN路径>/set_env.sh`），**再重试** `build.sh`，不得在未重试的情况下放弃。若**已做环境准备并重试后**仍失败，或测试失败导致任务无法完成，须在 [.codex/failed/](failed/) 留下反馈（将任务移入 failed 并填写失败原因，或在该目录下新增执行反馈文档），详见 [AGENTS.md](../AGENTS.md) 第 8.3 节。

### 2.2 确认 3rdparty 就绪

```bash
# 在 catlass_test 根目录
ls 3rdparty/catlass_priv
# 应存在 scripts/build.sh、examples/ 等
```

### 2.3 构建 torch_catlass_dev（priv 版本）

**验证时统一采用单算子编译**，以节省时间。在 **catlass_test 根目录** 执行。

**单算子编译前（避免包名冲突）：** 若此前已编译过其他算子或旧版本，建议先清理对应产物，再编译，以免 pip 安装时包名/版本冲突：

```bash
# 清理 priv 产物（可选，建议在单算子重新编译前执行）
rm -rf output/priv
```

**执行编译：**

```bash
# 单算子编译（推荐用于日常验证）
bash build.sh priv -o "basic_matmul"
```

- 脚本会将 `torch_catlass_dev/shared_lib` 与 `torch_catlass_dev/python_extension` 拷贝到 `3rdparty/catlass_priv/examples/` 后，仅编译指定算子并生成 python_extension 产物。
- 产物在 `output/priv/` 下（如 `libcatlass_torch.so`、`torch_catlass_dev-*.whl` 等）。

**单算子编译后（必须）：** 编译完成后**必须**执行 `pip install` 安装新生成的 wheel，否则无法在当次会话中运行针对该算子的 `pytest` 或 `import torch_catlass_dev` 使用新接口：

```bash
# 在 catlass_test 根目录安装刚编译的包（必做，否则 pytest 无法使用新算子）
pip install output/priv/torch_catlass_dev-*.whl --force-reinstall
```

- 使用 `--force-reinstall` 可覆盖已有同名包，确保加载的是本次编译产物。

**单算子编译后仅跑对应测试（代理必读）：** 单算子编译（`-o "算子名"`）时，wheel 中仅包含该算子。运行 pytest 时**只运行与本算子对应的测试文件**，不要运行其它算子的测试文件，否则未编译的算子会报错，整体结果为失败。示例：封装 matmul_swish 时只执行 `pytest torch_catlass_dev/tests/28_matmul_swish.py`。约定详见 [AGENTS.md](../AGENTS.md) 第 8.4 节。

**多算子或全量编译（按需使用）：**

```bash
# 编译多个指定算子
bash build.sh priv --operators "basic_matmul;single_core_splitk_matmul"
# 或简写 -o
bash build.sh priv -o "basic_matmul;conv"

# 全量编译（耗时较长，仅在有需要时使用）
bash build.sh priv
```

### 2.4 Python 依赖（运行 tests / 使用扩展时）

- **必须**：`torch`（建议 2.1+）、`torch-npu`（与 CANN 版本配套，见 [Ascend/pytorch](https://gitcode.com/ascend/pytorch)）、`pybind11`（构建时）。
- **可选**：`pybind11-stubgen`。

安装示例（按项目实际要求调整）：

```bash
pip install torch pybind11
# torch-npu 需从 Ascend 官方渠道安装，与 CANN 版本匹配
```

## 3. 验证环境已就绪

在 **catlass_test 根目录** 执行（**采用单算子编译验证**）：

```bash
# 1. 建议先清理再编译，避免包冲突
rm -rf output/priv

# 2. 单算子构建成功
bash build.sh priv -o "basic_matmul"
# 检查产物
ls output/priv/

# 3. 安装新编译的包（否则 pytest 无法使用新算子）
pip install output/priv/torch_catlass_dev-*.whl --force-reinstall

# 4. 单算子编译后只跑该算子对应测试（勿跑其它算子测试，见 AGENTS.md 8.4）
# 例如仅编译了 basic_matmul 时：
# pytest torch_catlass_dev/tests/00_basic_matmul.py
# 仅编译了 matmul_swish 时：
# pytest torch_catlass_dev/tests/28_matmul_swish.py
```

若除标准工具外不需要额外设置，在此明确说明即可；依赖或平台变更时请更新本文档。
