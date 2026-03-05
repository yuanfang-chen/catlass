# torch_catlass_dev · .codex 与 AGENTS 使用指南

本文档说明如何在 **torch_catlass_dev** 中使用 `.codex` 目录与 **AGENTS.md** 代理手册，供人类维护者与 AI 代理共同遵循。

---

## 1. .codex 是什么

`.codex` 是一套**约定目录与文件**，用于：

- **环境**：记录构建、依赖与验证命令（[.codex/environment.md](../environment.md)）。
- **规范**：记录项目结构、与 3rdparty examples 的对应关系、技术栈与入口（[.codex/SPEC.md](../SPEC.md)）。
- **任务**：开放任务放在 [.codex/tasks/](../tasks/)，完成后**先勾选任务内完成检查清单**再移动到 [.codex/done/](../done/)；无法完成的任务在填写失败原因后移动到 [.codex/failed/](../failed/)。
- **文档**：补充说明放在 [.codex/docs/](.)（如本使用指南）。

**注意：** `.codex` 不是“agents”本身，而是 **agents（AI 代理）要遵守和使用的目录与约定**；agents 的定义与行为规范在 [AGENTS.md](../../AGENTS.md) 中。

---

## 2. AGENTS.md 是什么

**AGENTS.md** 是**代理手册**，面向按该手册工作的 AI 代理（agents），规定：

- **第 0 节·自回归任务流**：算子接口封装并验证类任务**优先**按「主 Agent 控制任务流 + 子 Agent 1 接口封装 + 子 Agent 2 接口验证 + 自回归 Debug 循环（最多 3 轮）」执行，直到任务完成或失败收尾。详见 [AGENTS.md 第 0 节](../../AGENTS.md) 与 [task_flow_runbook.md](task_flow_runbook.md)。
- 如何用 `.codex/environment.md` 和 `.codex/SPEC.md` 准备环境与理解项目。
- 如何在 `.codex/tasks/` 创建任务、完成后**勾选清单并**移到 `.codex/done/`，失败时移到 `.codex/failed/` 并填写失败原因，以及如何写任务文档、做测试与文档更新。
- 任务模板、审计模板、Markdown 链接规则和与 catlass_test 构建的关系。

因此：**agents = 按 AGENTS.md 工作的 AI 代理**；**AGENTS.md = 这些 agents 的操作规范**。

---

## 3. 人类维护者：日常如何使用

1. **接手或派发任务**
   - 在 [.codex/tasks/](../tasks/) 中查看或创建任务文件（建议用 AGENTS.md 中的任务模板）。
   - 任务完成后，在任务文件中**勾选**「完成检查清单」全部项，再将对应 `.md` **移动**到 [.codex/done/](../done/)，并确保测试与文档已更新。

2. **环境与构建**
   - 按 [.codex/environment.md](../environment.md) 准备环境。
   - 在 **catlass_test 根目录** 执行**单算子编译**验证，例如：`bash build.sh priv -o "basic_matmul"`（见 [.codex/environment.md](../environment.md)）。

3. **理解项目与对应关系**
   - 阅读 [.codex/SPEC.md](../SPEC.md)，了解 torch_catlass_dev 与 3rdparty/catlass_priv examples 的对应关系（如 34_single_core_splitk_matmul → shared_lib kernel + python_extension wrapper + tests）。

4. **更新约定**
   - 依赖或构建方式变化时，更新 [.codex/environment.md](../environment.md)。
   - 目录结构或封装关系变化时，更新 [.codex/SPEC.md](../SPEC.md)。
   - 若希望代理行为变化，可修改 [AGENTS.md](../../AGENTS.md)。

---

## 4. AI 代理：如何按 AGENTS 执行

1. **开始前**
   - 阅读 [.codex/environment.md](../environment.md) 和 [.codex/SPEC.md](../SPEC.md)，确认环境与项目上下文。
   - 若有新需求，在 [.codex/tasks/](../tasks/) 中创建任务文件（使用 AGENTS.md 中的任务模板），并在「用户提示与澄清」中记录用户输入。
   - **算子封装并验证类任务**：优先按 [AGENTS.md 第 0 节](../../AGENTS.md) 的**自回归任务流**执行——主 Agent 控制任务流，调用子 Agent 1（接口封装）→ 子 Agent 2（接口验证）；验证失败时触发自回归 Debug 循环（最多 3 轮），直到完成或失败收尾。详见 [task_flow_runbook.md](task_flow_runbook.md)。

2. **执行中**
   - 保持任务原子、范围清晰；若产生新的待办，在 `.codex/tasks/` 中新建任务并链接。
   - 对仓库内文件使用标准 Markdown 相对路径链接（以 torch_catlass_dev 为根）。

3. **完成后**
   - 更新或补充测试、示例与文档（见 AGENTS.md「任务后要求」）。
   - **勾选**该任务文件中「完成检查清单」的全部项（`[ ]` → `[x]`），再将任务文件从 `.codex/tasks/` **移动**到 `.codex/done/`，并在提交信息中引用该任务。

4. **失败时**
   - 若任务无法完成，在任务文件中添加「失败原因」部分（日期、原因、可后续行动），再将文件**移动**到 `.codex/failed/`。

5. **审计**
   - 需要对某子目录或域做健康审计时，使用 AGENTS.md 中的审计模板在 `.codex/tasks/` 创建审计任务，直到不再产生新任务再移到 `.codex/done/` 并加日期后缀。

---

## 5. 与 catlass_test / catlass_DSL 的关系

- **catlass_test**：仓库根目录含 `build.sh`、`3rdparty/`、`torch_catlass_dev/`；构建命令在 catlass_test 根目录执行。
- **torch_catlass_dev**：本目录为“封装产物”的源码根目录，`.codex` 与 **AGENTS.md** 均位于此目录下；任务与文档中的路径均以 **torch_catlass_dev** 为根。
- **catlass_DSL**：另一仓库，其 `.codex` 与 AGENTS 实践被**参考**用于生成本目录的 `.codex` 与 AGENTS.md；两处约定可独立演进，仅保持结构一致即可。

---

## 6. 完整流程示例：封装新 example（如 28_matmul_swish）

下面以「把 catlass_priv 的某个 example（例如 **28_matmul_swish**）封装到 torch_catlass_dev」为例，说明整套 AGENTS + .codex 如何运作，以及你如何与 AI 交互。

### 6.1 流程概览

1. **你**在对话中给出需求（见下方交互语句例子）。
2. **AI 代理**按 [AGENTS.md](../../AGENTS.md) 工作。**推荐**：算子封装并验证类任务按 **自回归任务流**（[AGENTS.md 第 0 节](../../AGENTS.md)、[task_flow_runbook.md](task_flow_runbook.md)）执行：
   - **主 Agent** 控制任务流：创建/定位 [.codex/tasks/](../tasks/) 下任务文件（如 `add-matmul-swish-operator.md`），用任务模板填写目标、计划、完成检查清单等，并在「用户提示与澄清」中记录你的原话。
   - **子 Agent 1（接口封装）**：按 [.codex/SPEC.md](../SPEC.md) 与 [kernel_impl_guide.md](kernel_impl_guide.md) 实现 shared_lib kernel、注册算子、写 wrapper、写测试骨架。
   - **子 Agent 2（接口验证）**：按 [.codex/environment.md](../environment.md) 做环境准备，在 catlass_test 根目录做单算子编译、安装 whl、**仅跑本任务对应测试**并返回结果。
   - **自回归 Debug 循环**：若子 Agent 2 返回验证失败，主 Agent 将错误写入 prompt，再调子 Agent 1 或子 Agent 2 修复，最多 3 轮；未通过则失败收尾。
   - **完成后**：主 Agent 在任务文件中把「完成检查清单」全部勾选（`[ ]` → `[x]`），再把该任务文件**移动**到 [.codex/done/](../done/)。
3. 若执行中**无法完成**（构建失败、环境问题等）：
   - **构建失败且报错为「找不到 Torch」**：代理会先按 [environment.md](../environment.md) 2.1 做环境准备（使用系统 Python `/usr/bin/python3` 并加载 CANN），**再重试** build.sh，不会在未重试的情况下放弃。
   - **重试后仍失败或测试失败**：代理**必须在** [.codex/failed/](../failed/) 留下反馈——要么在任务文件中填写「失败原因」并把文件移到 failed/，要么在 failed/ 下新增执行反馈文档（记录关联任务、失败步骤、错误摘要等），详见 [AGENTS.md](../../AGENTS.md) 第 8.1 节与 [failed/README.md](../failed/README.md)。

### 6.2 与 AI 的交互语句例子（以 28_matmul_swish 为例）

你可以直接复制或改写下面任一句，在 **torch_catlass_dev** 或 **catlass_test** 根目录下对 AI 说（将 28_matmul_swish / matmul_swish 替换为其他 example 名 / 算子名即可）：

**推荐（自回归任务流）：**

```
请按自回归任务流执行：为 28_matmul_swish（matmul_swish）做算子接口封装并跑通测试。主 Agent 控制任务流，先调子 Agent 1 做接口封装，再调子 Agent 2 做接口验证；若验证失败则触发 Debug 循环（最多 3 轮），直到任务完成或失败收尾。
```

**一句说清需求 + 传统流程：**

```
请按 AGENTS 和 .codex 流程，把 catlass_priv 的 28_matmul_swish（matmul_swish）封装到 torch_catlass_dev：在 .codex/tasks/ 里创建任务文件，按 SPEC 做 shared_lib kernel、python_extension wrapper 和 tests，完成后勾选清单并把任务移到 .codex/done/。
```

**简短版：**

```
按 AGENTS 流程封装 28_matmul_swish 到 torch_catlass_dev，创建任务到 .codex/tasks/，做完后勾选并移到 done。
```

**带约束的版本：**

```
请把 3rdparty/catlass_priv/examples/28_matmul_swish 封装成 torch_catlass_dev 的算子。要求：遵循 AGENTS.md，在 .codex/tasks/ 新建任务（如 add-matmul-swish-operator.md），按 SPEC 实现 kernel + wrapper + 测试，单算子编译用 -o "matmul_swish"，全部通过后勾选完成检查清单并移动任务到 .codex/done/。
```

### 6.3 代理会做什么（对照 AGENTS）

**按自回归任务流时（推荐）：**

| 阶段       | 代理行为 |
|------------|----------|
| 接需求     | **主 Agent** 在 `.codex/tasks/` 创建或定位任务文件（如 `add-matmul-swish-operator.md`），用任务模板，记录你的用户提示。 |
| 接口封装   | **主 Agent** 调用**子 Agent 1**（mcp_task）：按 SPEC、kernel_impl_guide 实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架。 |
| 接口验证   | **主 Agent** 调用**子 Agent 2**（mcp_task）：按 environment.md 做环境准备，单算子编译、pip 安装、**仅跑本任务对应测试**，返回构建/测试结果。 |
| 自回归 Debug | 若子 Agent 2 返回失败，**主 Agent** 将错误写入 prompt，再调子 Agent 1（改实现）或子 Agent 2（修正命令/重试），最多 3 轮；未通过则失败收尾。 |
| 收尾       | **主 Agent** 在任务文件中将完成检查清单全部改为 `[x]`，把任务文件从 `.codex/tasks/` **移动**到 `.codex/done/`；失败时按 AGENTS.md [1b] 移入 `.codex/failed/`。 |

**不拆子 Agent 时（传统单 Agent）：** 接需求 → 执行（kernel + wrapper + tests）→ 验证（单算子编译、pip 安装、跑对应测试）→ 收尾。若中途失败：先对「找不到 Torch」类构建失败做环境准备并重试；重试后仍失败或测试失败时，必须在 `.codex/failed/` 留下反馈，不得静默结束。

### 6.4 你可后续做的事

- 在 [.codex/tasks/](../tasks/) 查看是否有 `add-matmul-swish-operator.md`，确认计划与进度。
- 在 [.codex/done/](../done/) 查看已完成任务与交付说明；若在 [.codex/failed/](../failed/)，查看失败原因与可后续行动。
- 用「请继续完成 .codex/tasks/add-matmul-swish-operator.md」或「请按 AGENTS 执行 tasks 里的 add-matmul-swish-operator 任务」让 AI 接着做未完成部分。

---

## 7. 快速参考

| 目的           | 位置或动作 |
|----------------|------------|
| 自回归任务流说明 | [AGENTS.md 第 0 节](../../AGENTS.md)；[.codex/docs/multi_agent_workflow.md](multi_agent_workflow.md) |
| 如何启动自回归流程（主 Agent 步骤、prompt 要点） | [.codex/docs/task_flow_runbook.md](task_flow_runbook.md) |
| 查环境与构建   | [.codex/environment.md](../environment.md) |
| 查项目与对应关系 | [.codex/SPEC.md](../SPEC.md) |
| 测试文件 docstring 规范 | [.codex/docs/test_file_spec.md](test_file_spec.md)（样例信息、接口参数表、约束信息） |
| shared_lib kernel 结构约定 | [.codex/docs/kernel_impl_guide.md](kernel_impl_guide.md)（KernelChooser、visit 统一结构） |
| 开放任务       | [.codex/tasks/](../tasks/) |
| 已完成任务     | [.codex/done/](../done/)（须先勾选清单再移入） |
| 失败/未完成任务 | [.codex/failed/](../failed/)（须填写失败原因后移入） |
| 代理行为规范   | [AGENTS.md](../../AGENTS.md) |
| 本使用指南     | [.codex/docs/usage_guide.md](usage_guide.md) |
| 构建与安装（单算子） | 在 catlass_test 根目录：`rm -rf output/priv` → `bash build.sh priv -o "算子名"` → `pip install output/priv/torch_catlass_dev-*.whl --force-reinstall` |
