---
name: autoregressive-operator-encapsulation-flow
description: 按自回归任务流执行算子接口封装与验证。主 Agent 控制流程，先调子 Agent 1 做接口封装、再调子 Agent 2 做接口验证；验证失败时触发 Debug 循环（最多 3 轮），直到任务完成或失败收尾。适用于用户要求「为 example X 做算子接口封装并跑通测试」或「按自回归任务流执行」的场景。
---

# 自回归任务流：算子接口封装与验证

本技能描述如何按**自回归任务流**执行「算子接口封装 + 跑通测试」：主 Agent 编排，子 Agent 1 负责接口封装，子 Agent 2 负责接口验证；验证失败时进入自回归 Debug 循环（最多 3 轮），通过或失败后由主 Agent 收尾。

## 何时使用

- 用户说「为 example XXX 做算子接口封装并跑通测试」或「为 17_gemv_aiv / 22_padding_splitk_matmul 做算子接口封装并跑通测试」。
- 用户明确要求「按自回归任务流执行」并引用 `.codex/tasks/` 下某任务。

**用户启动示例（可直接复用）：**

> 请按自回归任务流执行：为 17_gemv_aiv/22_padding_splitk_matmul 做算子接口封装并跑通测试。主 Agent 控制任务流，先调子 Agent 1 做接口封装，再调子 Agent 2 做接口验证；若验证失败则触发 Debug 循环（最多 3 轮），直到任务完成或失败收尾。

## 角色与职责

| 角色 | 职责 |
|------|------|
| **主 Agent** | 解析意图；创建/定位 `.codex/tasks/` 下任务；按序调用子 Agent 1 → 子 Agent 2；根据子 Agent 2 返回判断通过与否；失败时触发 Debug 循环（错误写入 prompt，再调子 Agent 1 或 2），**最多 3 轮**；按 [1a] 或 [1b] 收尾。 |
| **子 Agent 1（接口封装）** | 由主 Agent 通过 `mcp_task` 启动。按任务文件与 SPEC、kernel_impl_guide、test_file_spec 实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架；路径以 **torch_catlass_dev** 为根。 |
| **子 Agent 2（接口验证）** | 由主 Agent 通过 `mcp_task` 启动。按 environment.md 2.1 做环境准备，在 **catlass_test 根目录** 执行构建、pip 安装、**仅跑本任务对应测试文件**；返回构建/测试结果。 |

## 主 Agent 执行步骤

1. **创建或定位任务**  
   若 `.codex/tasks/` 下无对应任务，按 [AGENTS.md 任务模板](../../AGENTS.md#4-任务模板) 创建；否则定位该任务文件。

2. **调用子 Agent 1（接口封装）**  
   - `subagent_type`: `generalPurpose` 或 `explore`  
   - `description`: 如「接口封装」  
   - `prompt`: 写明任务文件路径、torch_catlass_dev 为根、需遵守 SPEC、kernel_impl_guide、test_file_spec；要求实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架。若为 Debug 轮，需附上一轮子 Agent 2 的错误输出与修复要求。

3. **调用子 Agent 2（接口验证）**  
   - `subagent_type`: `shell` 或 `generalPurpose`  
   - `description`: 如「接口验证」  
   - `prompt`: 写明在 **catlass_test 根目录** 按 `.codex/environment.md` 2.1 做环境准备；执行 `rm -rf output/priv`（可选）、`bash build.sh priv -o "算子名"`、`pip install output/priv/torch_catlass_dev-*.whl --force-reinstall`；**只跑本任务对应测试文件**（如 `pytest torch_catlass_dev/tests/xx_operator.py`）；返回完整构建/测试输出与是否通过。

4. **根据子 Agent 2 返回判断**  
   - **通过**：本任务对应测试全部通过 → 主 Agent 按 AGENTS.md [1a] 勾选清单、将任务移入 `.codex/done/`，汇报并结束。  
   - **失败**：进入自回归 Debug，**Debug 轮数 +1**；若**已满 3 轮**则不再循环，按 [1b] 做失败收尾。

5. **自回归 Debug 循环（最多 3 轮）**  
   - 将子 Agent 2 的**错误输出与上下文**写入下一轮 `mcp_task` 的 prompt。  
   - **接口/实现问题**（编译错误、符号未注册、测试断言失败）→ 再调**子 Agent 1** 修复，然后主 Agent 回到步骤 3 再调子 Agent 2。  
   - **环境/命令问题**（未做环境准备、测试命令错误）→ 再调**子 Agent 2**，要求按 environment.md 2.1 准备或重试并返回结果。  
   - **修改范围**：所有相关改动仅限 **torch_catlass_dev** 下；不得修改 3rdparty（会被从 torch_catlass_dev 复制过去的内容覆盖，对 3rdparty 的修改无效）。主 Agent 在 Debug 轮给子 Agent 1 的 prompt 中须明确提醒此约束。  
   - 重复直到：**通过**（收尾）、**Debug 已达 3 轮**（按 [1b] 写失败原因并移入 `.codex/failed/`）、或**用户中止**（按 [1b] 移入 `.codex/failed/`）。

## 收尾约定

- **任务完成 [1a]**：勾选任务文件中「完成检查清单」下所有项；将任务文件从 `.codex/tasks/` **移动**到 `.codex/done/`。  
- **任务失败 [1b]**：在任务文件中添加「失败原因」（日期、原因、可后续行动）；将任务文件**移动**到 `.codex/failed/`。若以执行反馈形式记录，须在 `.codex/failed/` 留下可追溯文档（见 [AGENTS.md](../../AGENTS.md) §8.1）。

## 修改范围与 Debug 说明

**所有相关代码改动必须在 torch_catlass_dev 目录下进行。** 不得修改 3rdparty 下的内容：3rdparty 会被从 torch_catlass_dev 复制过去的内容覆盖，对 3rdparty 的修改无效。主 Agent 在 Debug 轮调用子 Agent 1 时，应在 prompt 中明确提醒「仅可修改 torch_catlass_dev 下文件，不得修改 3rdparty」。

## 子 Agent prompt 要点

- **子 Agent 1**：须包含 ① 仓库根为 catlass_test、代码根为 torch_catlass_dev；② 任务文件路径；③ 算子名与对应测试文件名；④ 遵守的文档（SPEC、kernel_impl_guide、test_file_spec）；⑤ **仅可修改 torch_catlass_dev 下文件，不得修改 3rdparty**；Debug 轮时 ⑥ 上一轮错误输出与修复要求。  
- **子 Agent 2**：须包含 ① 工作目录为 catlass_test 根；② 环境准备要求（environment.md 2.1）；③ 构建与 pip 安装命令；④ **仅运行本任务对应测试**的 pytest 命令；重试轮时 ⑤ 上一轮错误摘要与修正要求。

## 环境与单算子测试范围

- 执行 `build.sh` 前须按 `.codex/environment.md` 2.1 做环境准备（系统 Python、source CANN set_env.sh）。  
- 单算子编译（`-o "算子名"`）时，**只运行本任务对应的测试文件**，不得在同一条 pytest 命令中加入其他算子测试。

## 参考文档

- 主 Agent 执行步骤与启动方式：[.codex/docs/task_flow_runbook.md](../../docs/task_flow_runbook.md)  
- 角色划分与 mcp_task 参数示例：[.codex/docs/multi_agent_workflow.md](../../docs/multi_agent_workflow.md)  
- 任务协议、收尾与失败反馈：[AGENTS.md](../../AGENTS.md) 第 0、1、8 节  
