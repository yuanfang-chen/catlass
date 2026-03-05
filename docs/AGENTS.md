# 代理手册（AGENTS.md）

> **适用范围:** 本手册适用于 **torch_catlass_dev**（catlass_test 下基于 catlass_priv examples 的 PyBind/Torch 封装产物）。  
> **目的:** 为代理定义清晰、可审计的工作流，使用仓库内的 Markdown 文件来创建、执行、测试、记录和完成任务，并提供**审计模板**以持续改善项目健康状况。

---

## 0) 自回归任务流（推荐执行模式）

当任务涉及**算子接口封装并验证**（如新增 example 封装、跑通构建与测试）时，**优先**按自回归任务流执行：主 Agent 控制任务流，子 Agent 1 负责接口封装、子 Agent 2 负责接口验证；验证失败时进入**自回归 Debug 循环**，直到任务完成或失败收尾。

**角色与职责：**

| 角色 | 职责 |
|------|------|
| **主 Agent** | 解析用户意图；创建/定位 `.codex/tasks/` 下任务文件；按顺序调用子 Agent 1 → 子 Agent 2；根据子 Agent 2（接口验证）的返回**判断是否通过**；若验证失败则触发 Debug 循环（将错误信息写入 prompt，再调子 Agent 1 或子 Agent 2）；**Debug 最多进行 3 轮**，若 3 轮后仍未通过则终止并做失败收尾；按 [1a](#1a-任务完成时的收尾) 或 [1b](#1b-失败任务的记录) 做任务收尾。 |
| **子 Agent 1（接口封装）** | 由主 Agent 通过 `mcp_task` 启动。根据任务文件与 [SPEC.md](.codex/SPEC.md)、[kernel_impl_guide.md](.codex/docs/kernel_impl_guide.md)、[test_file_spec.md](.codex/docs/test_file_spec.md) 实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架；路径以 **torch_catlass_dev** 为根。 |
| **子 Agent 2（接口验证）** | 由主 Agent 通过 `mcp_task` 启动。按 [.codex/environment.md](.codex/environment.md) 做环境准备，在 **catlass_test 根目录** 执行构建、pip 安装、**仅运行本任务对应测试文件**；返回构建/测试结果。环境准备与重试约定见 [.codex/docs/task_flow_runbook.md](.codex/docs/task_flow_runbook.md)。 |

**自回归 Debug 循环与轮数限制：**

- 主 Agent 调用子 Agent 2 后，若返回为**构建失败**或**测试失败**，将错误输出写入**下一轮 mcp_task 的 prompt**，再调子 Agent 1（接口/实现问题）或子 Agent 2（环境/命令问题）。
- **Debug 轮数上限为 3**：若连续 3 轮 Debug 后验证仍未通过，主 Agent 须终止循环，按 [1b](#1b-失败任务的记录) 做失败收尾并移入 `.codex/failed/`，不得无限循环。
- 详细步骤与子 Agent prompt 要点见 [.codex/docs/task_flow_runbook.md](.codex/docs/task_flow_runbook.md)、[.codex/docs/multi_agent_workflow.md](.codex/docs/multi_agent_workflow.md)。

**如何运行：** 在 Cursor Agent 对话中提出「为 example X 做算子封装并跑通测试」或引用 `.codex/tasks/` 下某任务并说明「按自回归任务流执行」即可。主 Agent 按上述文档编排。非封装类任务（如纯文档、审计）可不走子 Agent，由主 Agent 直接按下文任务协议执行。

---

## 1) 任务协议

**环境与规范要求:**

* 维护 [`.codex/environment.md`](.codex/environment.md)，包含为 torch_catlass_dev 准备执行环境所需的确切命令（构建、依赖、验证）。
  * **执行构建前**须按该文档「2.1 构建前环境准备」操作：若当前 Python 找不到 torch，须使用系统 Python（`/usr/bin/python3`，可通过 `export PATH="/usr/bin:$PATH"` 实现），并执行 `source <CANN路径>/ascend-toolkit/set_env.sh`，以保证 CMake 找到 Torch 编译成功。
  * 每当依赖项、构建脚本或平台先决条件发生变化时更新该文件。
  * 若除标准工具外不需要额外设置，请在文件中明确说明，并包含确认环境已就绪的验证命令。
* 维护 [`.codex/SPEC.md`](.codex/SPEC.md)，包含项目的高级结构、与 3rdparty examples 的对应关系、技术栈、架构与主要入口点。
  * 随仓库发展更新规范，以便新贡献者在处理任务前快速理解上下文。

**任务文件位置:**

* **开放任务:** `.codex/tasks/`
* **已完成任务:** `.codex/done/`
* **失败/未完成任务:** `.codex/failed/`

**规则:**

1. 若任务**不存在**，使用下面的[任务模板](#4-任务模板)在 `.codex/tasks/` 中**创建**一个 Markdown 文件。
2. 当 `.codex/tasks/` 中的任务**已执行并完全完成**时，必须先**[完成收尾](#1a-任务完成时的收尾)**（勾选清单并移动文件），再视为完成。
3. 当任务**因故无法完成**（放弃、阻塞、构建/测试持续失败、用户中止等）时，**必须在 `.codex/failed/` 留下可追溯的反馈**：将任务文件移入 `.codex/failed/` 并在文件内添加 **「失败原因」**（见[失败任务约定](#1b-失败任务的记录)），**或**在 `.codex/failed/` 中新增**执行反馈**文档（见 [8.1](#81-失败时的反馈)），不得在无任何 failed 记录的情况下结束。
4. 任务执行过程中发现的**待处理或后续项目**须拆分为 `.codex/tasks/` 中的**新任务文件**（每个关注点一个任务）。
5. 保持任务**原子性**和**范围明确**，优先使用多个小任务而非单一过载任务。
6. 对仓库内文件使用**标准 Markdown 链接**（如 [`shared_lib/README.md`](shared_lib/README.md)、[`python_extension/README.md`](python_extension/README.md)、[`.codex/docs/`](.codex/docs/)）。
7. **一个 PR → 一个 `.codex/done/` 条目。** 每个拉取请求对应一个 `.codex/done/` 中的 Markdown 日志，总结该 PR 涵盖的工作；同一 PR 的后续更新应**更新该日志文件**而非新建。
8. **在任务文件的专门部分记录每个用户提示**，便于审查者追踪指令。
9. 若任务描述或用户提示**不清楚**或需**重大假设**，执行前提出 **1–3 个澄清问题**，并在任务文件中记录问答；在规范明确或用户明确允许假设前**不要**继续。

**文件命名约定:**

* 新任务 / 已完成 / 失败任务分别用 `.codex/tasks/`、`.codex/done/`、`.codex/failed/` 下的 `<短横线标题>.md`；**名称冲突**时使用时间戳或计数器后缀（如 `-2025-02-25`、`-v2`）。

### 1a) 任务完成时的收尾

**完成** `.codex/tasks/` 中某任务后，代理**必须**按顺序执行，缺一不可：

1. **勾选完成检查清单**：在该任务 Markdown 文件中，将「完成检查清单」下所有 `* [ ]` 改为 `* [x]`（表示已勾选）。
2. **移动文件**：将该任务文件从 `.codex/tasks/` **移动**到 `.codex/done/`，保持文件名不变（如 `add-xxx-operator.md` → `.codex/done/add-xxx-operator.md`）。

未勾选或未移动视为**未按规范收尾**，任务状态应仍视为开放。

### 1b) 失败任务的记录

当任务无法完成、需归档到 `.codex/failed/` 时，在移动前**必须在**任务文件中添加如下部分并填写：

```markdown
## 失败原因
- **日期**: {{YYYY-MM-DD}}
- **原因**: {{简要说明为何未完成，如：构建持续失败、依赖缺失、用户中止、范围变更等}}
- **可后续行动**: {{若有，如：待环境就绪后重试、需新任务拆解等}}
```

然后将该文件**移动**到 `.codex/failed/`。

只要发生**构建失败**或**测试失败**且任务未完成，须在 `.codex/failed/` 中留下其一：(1) 已填写「失败原因」并移入 failed 的该任务文件，或 (2) 一份**执行反馈**文档（如 `执行反馈-<任务短名>-<YYYY-MM-DD>.md`），内容至少包含：关联任务、日期、已执行步骤、失败步骤、错误摘要、可后续行动。详见 [8.1](#81-失败时的反馈)。

---

## 2) 任务后要求（在**每个**任务后执行）

以下为**完成前须满足的交付与质量要求**；全部满足后再按 [1a](#1a-任务完成时的收尾) 执行收尾。在将任务移动到 `done` 之前：

1. **测试与示例**
   * 添加或更新测试（如 `tests/` 下对应用例）。测试文件须符合 [.codex/docs/test_file_spec.md](.codex/docs/test_file_spec.md)（含 docstring 结构、Golden 输入构造、矩阵 Layout 与传入约定等）。
   * **任务完成的前提**：须使**本任务涉及的测试**全部通过。单算子编译时只运行对应测试文件，约定见第 [8.2](#82-单算子编译时的测试范围与验收) 节。通过后方可认为任务 done 并移动至 `.codex/done/`。
   * 在 `.codex/done/` 条目中记录涉及的测试（新创建、修改或覆盖本任务的现有测试）。
   * 提供可运行示例（脚本或代码片段）；若不适用，在任务文件的「测试与示例」部分说明原因并告知用户。
2. **文档**
   * 如需则更新 `shared_lib/README.md`、`python_extension/README.md`、[`.codex/docs/`](.codex/docs/) 等，确保行为与示例一致。
3. **代码检查与格式化** 按项目标准执行。涉及 **shared_lib kernel** 时须符合 [.codex/docs/kernel_impl_guide.md](.codex/docs/kernel_impl_guide.md)，典型约定与参考见下表：

   | 约定类型 | 说明 | 参考 |
   |----------|------|------|
   | KernelChooser 与 visit 结构 | 保留类型分发与布尔参数展开，与现有 kernel 一致 | [kernel_impl_guide.md](.codex/docs/kernel_impl_guide.md) §2；[matmul_swish.cpp](shared_lib/src/kernels/matmul_swish.cpp)、[matmul_gelu.cpp](shared_lib/src/kernels/matmul_gelu.cpp) |
   | padding_splitk 类 | aNeedPadding/bNeedPadding 在 kernel 内按 layout 与 align 计算，不写入 KernelInfo；输出与 example hostC 一致，CType 为中间累加 fp32 | [kernel_impl_guide.md](.codex/docs/kernel_impl_guide.md) §4；[padding_splitk_matmul.cpp](shared_lib/src/kernels/padding_splitk_matmul.cpp) |

4. **提交信息** 引用任务文件名并简要总结变更。

---

## 3) Markdown 链接规则

编写指向本仓库内文件的 `.md` 时，使用**标准 Markdown 链接**。示例：

* 链接到 shared_lib 说明: [`shared_lib/README.md`](shared_lib/README.md)
* 链接到 python_extension 说明: [`python_extension/README.md`](python_extension/README.md)
* 链接到 Codex 文档: [`.codex/docs/`](.codex/docs/)
* 链接到任务: [`.codex/tasks/example-task.md`](.codex/tasks/example-task.md)

---

## 4) 任务模板

使用以下模板创建新任务，保存为 `.codex/tasks/<短横线标题>.md`。

````markdown
# {{任务标题}}

- **ID**: {{任务ID}}
- **创建日期**: {{创建日期_YYYY_MM_DD}}
- **负责人**: {{代理或团队}}
- **状态**: 开放

## 目标
描述结果与成功标准。

## 用户提示与澄清
- **用户提示:** {{粘贴用户提示}}
- **澄清:** Q: {{问题}} / A: {{回答}}

## 计划
1. 步骤 1
2. 步骤 2
3. 步骤 3

## 交付物
- 代码变更与位置（如 shared_lib、python_extension、tests）
- 更新的文档（链接到具体文件）
- 测试与示例

## 测试与示例
- **测试策略:** 单元/集成/e2e 等。
- **测试文件 docstring:** 新增或修改的 `tests/` 下测试函数须符合 [.codex/docs/test_file_spec.md](.codex/docs/test_file_spec.md)，包含样例信息、接口参数表、约束信息（仅与 example 的转置与数据类型一致，不做泛化；可参考 [tests/34_single_core_splitk_matmul.py](tests/34_single_core_splitk_matmul.py)）。
- **运行命令:** 执行 build/测试前按 [.codex/environment.md](.codex/environment.md) 2.1 做环境准备，再在 catlass_test 根目录执行：`rm -rf output/priv`（可选）、`bash build.sh priv -o "算子名"`，`pip install output/priv/torch_catlass_dev-*.whl --force-reinstall`。单算子编译时只运行本任务对应测试文件，见第 [8.2](#82-单算子编译时的测试范围与验收) 节。
- **示例:** 如何运行/使用新功能；若不适用则说明原因。

## 代码检查与质量
- 代码检查/格式化命令、静态分析或类型检查（如适用）。若涉及 shared_lib kernel，须符合 [.codex/docs/kernel_impl_guide.md](.codex/docs/kernel_impl_guide.md)（保留 KernelChooser 与 visit 结构）。

## 文档更新
列出需更新的文档并链接：如 [`.codex/SPEC.md`](.codex/SPEC.md)、[`shared_lib/README.md`](shared_lib/README.md) 等。

## 注意事项 / 风险
假设、迁移或破坏性变更。

## 完成检查清单
* [ ] 代码已实现
* [ ] 测试已编写/更新并通过
* [ ] **本任务涉及的测试全部通过**（单算子编译时只跑对应测试文件，见 [8.2](#82-单算子编译时的测试范围与验收)）
* [ ] 示例已添加/更新
* [ ] 文档已根据需要更新
* [ ] 代码检查/格式化已通过
* [ ] 审查完成
* [ ] **完成收尾：先将以上各项全部勾选（改为 `* [x]`），再将本文件移动到** `.codex/done/`
````

---

## 5) 审计模板

对某文件夹或域做健康审计时使用本模板。审计文件**保留在** `.codex/tasks/` **中**，直到不再产生新任务。

**创建位置:** `.codex/tasks/{{文件夹或域名称}}-audit.md`

- **范围:** 指定文件夹或域（如 `shared_lib`、`python_extension`、`tests`）。
- **要检查:** 任务完整性、测试与示例、功能与文档一致性、内部 API 使用、依赖项等。
- **发现:** 用文件/行链接描述问题。
- **行动:** 对每个发现用[任务模板](#4-任务模板)在 `.codex/tasks/` 创建新任务并在此链接。
- **退出标准:** 重新运行审计不再产生新任务时，按 [1a](#1a-任务完成时的收尾) 收尾，将本文件移入 `.codex/done/`，文件名附加 `-{{YYYY_MM_DD}}.md`（如 `shared_lib-audit-2025-02-25.md`）。

---

## 6) 示例

- **新功能任务:** 创建 `.codex/tasks/add-xxx-operator.md`，完成后按 [1a](#1a-任务完成时的收尾) 收尾，移入 `.codex/done/add-xxx-operator.md`。
- **审计任务:** 创建 `.codex/tasks/shared_lib-audit.md`，若重新运行不再产生新任务则按 1a 收尾，移入 `.codex/done/shared_lib-audit-{{YYYY_MM_DD}}.md`。
- **失败任务:** 无法完成时，在文件中添加[失败原因](#1b-失败任务的记录)后移入 `.codex/failed/<短横线标题>.md`。

---

## 7) 代理提示

- **算子封装并验证类任务**：优先按 [第 0 节](#0-自回归任务流推荐执行模式) 的自回归任务流执行；主 Agent 先调子 Agent 1（接口封装）再调子 Agent 2（接口验证），验证失败时触发 Debug 循环（最多 3 轮）。详见 [.codex/docs/task_flow_runbook.md](.codex/docs/task_flow_runbook.md)。
- **任务完成时**：按 [1a](#1a-任务完成时的收尾) 执行收尾。
- **任务失败时**：按 [1b](#1b-失败任务的记录) 填写失败原因并移入 `.codex/failed/`；须在 failed 中留下反馈（见第 8.1 节）。
- **环境准备与构建**：子 Agent 2 执行 build 前须按 [.codex/environment.md](.codex/environment.md) 2.1 做环境准备；环境类失败时的重试与 failed 反馈约定见 [.codex/docs/task_flow_runbook.md](.codex/docs/task_flow_runbook.md)。
- **单算子编译后跑测试**：只运行本任务对应测试文件，见第 [8.2](#82-单算子编译时的测试范围与验收) 节。
- 优先与单个任务对应的小 PR。
- 用标准 Markdown 链接交叉引用任务、审计与文档。
- 发现无关问题时**新建单独任务**，不扩大当前任务范围。
- 通过 PR 迭代更新本手册与模板。

---

## 8) 与 catlass_test 构建的关系

- 构建在 **catlass_test 仓库根目录** 执行：`bash build.sh priv`（或带 `-o "算子名"` 单算子编译）。
- **环境准备**：执行 `build.sh` 前须按 [.codex/environment.md](.codex/environment.md) 2.1 做环境准备（系统 Python、source CANN）；具体步骤与「构建失败时的重试、failed 反馈」由**子 Agent 2（接口验证）**按 [.codex/docs/task_flow_runbook.md](.codex/docs/task_flow_runbook.md) 执行。
- **其他约定**：单算子编译前建议 `rm -rf output/priv`；编译后须 `pip install output/priv/torch_catlass_dev-*.whl --force-reinstall`。路径以 **torch_catlass_dev** 为根。

### 8.1 失败时的反馈

构建或测试失败且任务未完成时，须在 `.codex/failed/` 留下可追溯反馈：在任务文件中填写 [1b](#1b-失败任务的记录) 的「失败原因」并移入 failed，或在该目录下新增执行反馈文档（关联任务、日期、失败步骤、错误摘要、可后续行动）。

### 8.2 单算子编译时的测试范围与验收

- 单算子编译（`-o "算子名"`）时，生成的 wheel 仅包含该算子；未编译的算子不可用。
- 执行 pytest 时**只运行本任务对应的测试文件**（如 `pytest torch_catlass_dev/tests/28_matmul_swish.py`），不得在同一条命令中加入其他算子测试。
- 验收以「本任务涉及的测试全部通过」为准；报告结论时不得声称「tests/ 下所有样例全部通过」。
