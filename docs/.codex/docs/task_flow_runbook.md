# 自回归任务流 — 如何运行

本文说明如何让**主 Agent** 按「主 Agent 控制任务流 + 子 Agent 1 接口封装 + 子 Agent 2 接口验证 + 自回归 Debug 循环」执行，直到任务完成或失败收尾。与 [AGENTS.md](../AGENTS.md) 第 0 节、[multi_agent_workflow.md](multi_agent_workflow.md) 配套使用。

---

## 1. 角色与职责（简要）

| 角色 | 职责 |
|------|------|
| **主 Agent** | 控制任务流：创建/定位任务 → 调子 Agent 1（封装）→ 调子 Agent 2（验证）→ 若失败则自回归 Debug（再调子 Agent 1 或 2），**Debug 最多 3 轮**，通过或收尾。 |
| **子 Agent 1（接口封装）** | 实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架；遵守 SPEC、kernel_impl_guide、test_file_spec。 |
| **子 Agent 2（接口验证）** | 环境准备 + 构建 + pip 安装 + **仅跑本任务对应测试**；返回构建/测试结果。环境准备与构建失败重试见下文第 5 节。 |

---

## 2. 如何启动（用户侧）

在 **Cursor 的 Agent 对话** 中，用自然语言说明要做的事，并**明确要求按自回归任务流**执行。示例：

```
请按自回归任务流执行：为 example XXX 做算子接口封装并跑通测试。主 Agent 控制任务流，先调子 Agent 1 做接口封装，再调子 Agent 2 做接口验证；若验证失败则触发 Debug 循环（最多 3 轮），直到任务完成或失败收尾。
```

或直接引用已有任务文件：

```
请按 torch_catlass_dev/.codex/tasks/add-xxx-operator.md 与自回归任务流执行：主 Agent 编排，子 Agent 1 接口封装，子 Agent 2 接口验证，验证失败则自回归 Debug 循环（最多 3 轮）直到完成。
```

主 Agent 将：

1. 创建或定位 `.codex/tasks/` 下任务文件；
2. 按下面「主 Agent 执行步骤」依次调用子 Agent 1、子 Agent 2，并根据验证结果决定是否进入 Debug 循环（不超过 3 轮）；
3. 任务通过时按 AGENTS.md [1a] 收尾，失败时按 [1b] 移入 `.codex/failed/` 并汇报。

---

## 3. 主 Agent 执行步骤（自回归循环）

以下由**主 Agent** 在对话中按顺序执行；子 Agent 通过 `mcp_task` 启动，prompt 须自洽（含仓库路径、任务文件、算子名、测试文件、上一轮错误等）。

1. **创建或定位任务**  
   若 `.codex/tasks/` 下尚无对应任务，按 [AGENTS.md 任务模板](../AGENTS.md#4-任务模板) 创建；否则定位该任务文件。

2. **调用子 Agent 1（接口封装）**  
   - `subagent_type`: `generalPurpose` 或 `explore`  
   - `description`: 如「接口封装」  
   - `prompt`: 写明任务文件路径（如 `.codex/tasks/add-xxx-operator.md`）、torch_catlass_dev 为根、需遵守 SPEC、[kernel_impl_guide.md](kernel_impl_guide.md)、[test_file_spec.md](test_file_spec.md)；要求实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架。

3. **调用子 Agent 2（接口验证）**  
   - `subagent_type`: `shell` 或 `generalPurpose`  
   - `description`: 如「接口验证」  
   - `prompt`: 写明在 **catlass_test 根目录** 按 [.codex/environment.md](../environment.md) 2.1 做环境准备（见第 5 节）；执行 `rm -rf output/priv`（可选）、`bash build.sh priv -o "算子名"`、`pip install output/priv/torch_catlass_dev-*.whl --force-reinstall`；**只跑本任务对应测试文件**（如 `pytest torch_catlass_dev/tests/xx_operator.py`）；返回完整构建/测试输出与是否通过。

4. **根据子 Agent 2 的返回判断**  
   - **通过**：本任务对应测试全部通过 → 主 Agent 按 AGENTS.md [1a] 勾选清单、将任务文件移入 `.codex/done/`，向用户汇报并结束。  
   - **失败**：构建或测试失败 → 进入步骤 5（自回归 Debug），且 **Debug 轮数 +1**；若 **Debug 已满 3 轮** 则不再循环，直接按 [1b] 做失败收尾。

5. **自回归 Debug 循环（最多 3 轮）**  
   - 将子 Agent 2 的**错误输出与上下文**写入下一轮 mcp_task 的 prompt。  
   - **若判断为接口/实现问题**（如编译错误、符号未注册、测试断言失败）：再调**子 Agent 1**，要求根据错误信息修改实现后，主 Agent 回到步骤 3 再调子 Agent 2 验证。  
   - **若判断为环境/命令问题**（如未做环境准备、测试命令错误）：再调**子 Agent 2**，要求按 [第 5 节](#5-子-agent-2-环境准备与构建失败重试) 做环境准备或重试并返回结果。  
   - 重复步骤 4～5，直到：**通过**（则收尾）、**Debug 已达 3 轮**（则终止并按 [1b] 写失败原因并移入 `.codex/failed/`）、或**用户中止 / 明确放弃**（则按 [1b] 移入 `.codex/failed/`）。

---

## 4. 子 Agent prompt 要点

- **子 Agent 1（接口封装）**：必须包含 ① 仓库根为 catlass_test、代码根为 torch_catlass_dev；② 任务文件路径；③ 算子名与对应测试文件名；④ 遵守的文档（SPEC、kernel_impl_guide、test_file_spec）。若为 Debug 轮，还需 ⑤ 上一轮子 Agent 2 的错误输出与修复要求。  
- **子 Agent 2（接口验证）**：必须包含 ① 工作目录为 catlass_test 根；② 环境准备要求（[.codex/environment.md](../environment.md) 2.1，详见下文第 5 节）；③ 构建与 pip 安装命令；④ **仅运行本任务对应测试**的 pytest 命令；若为重试轮，需 ⑤ 上一轮错误摘要与修正要求。

---

## 5. 子 Agent 2：环境准备与构建失败重试

**环境准备（执行 build.sh 前必须完成）**  
在**同一终端会话**中先完成以下步骤，再执行 `build.sh`：

1. 若当前 `python3` 找不到 torch：使用系统 Python，执行 `export PATH="/usr/bin:$PATH"`（使 `python3` 指向 `/usr/bin/python3`）。
2. 加载 Ascend 环境：执行 `source <本机CANN路径>/ascend-toolkit/set_env.sh`（路径见 [.codex/environment.md](../environment.md) 示例）。
3. 然后执行 `bash build.sh priv -o "算子名"` 等构建命令。

**构建失败且疑似环境原因时**  
若报错包含「Could not find a package configuration file provided by "Torch"」或「Could not find Torch」等，且当前会话未曾按上述步骤做环境准备，则子 Agent 2 须先在同一终端完成环境准备后**再次执行** `build.sh`（及此前清理命令如 `rm -rf output/priv` 如需要），不得未重试即返回失败。

**重试后仍失败或测试失败时**  
主 Agent 须在 `.codex/failed/` 留下可追溯反馈（任务文件填失败原因并移入 failed，或在该目录新增执行反馈文档），见 [AGENTS.md §8.1](../AGENTS.md#81-失败时的反馈)。

---

## 6. 与 AGENTS.md 的衔接

- 任务创建、完成收尾、失败归档均按 [AGENTS.md](../AGENTS.md) 执行；**仅主 Agent** 负责移动任务文件、勾选清单、写失败原因。  
- 单算子编译与测试范围遵守 AGENTS.md [8.2](../AGENTS.md#82-单算子编译时的测试范围与验收)：单算子编译后**只跑本任务对应测试文件**。

---

## 7. 演示与扩展

- **仅演示流程（不改业务代码）**：见 [demo_autoregressive_runbook.md](demo_autoregressive_runbook.md) 与任务 [demo-autoregressive-flow.md](../tasks/demo-autoregressive-flow.md)、[demo-autoregressive-loop-debug.md](../tasks/demo-autoregressive-loop-debug.md)。  
- **mcp_task 参数与示例**：见 [multi_agent_workflow.md](multi_agent_workflow.md) 第 5 节。
