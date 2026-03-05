# 自回归任务流说明

本文档说明在 Cursor 中「1 个主 Agent + 2 个子 Agent」的自回归任务流：主 Agent **控制任务流**，子 Agent 1 负责**接口封装**，子 Agent 2 负责**接口验证**（构建与测试）；验证失败时主 Agent 触发 **自回归 Debug 循环**（再调子 Agent 1 或 2），**最多 3 轮**，直到任务完成或失败收尾。主 Agent 通过 `mcp_task` 多次启动子 Agent，并根据返回结果决定下一步。与 [AGENTS.md](../AGENTS.md) 第 0 节、[task_flow_runbook.md](task_flow_runbook.md) 配套使用。

---

## 1. 角色划分

| 角色 | 实现方式 | 职责 |
|------|----------|------|
| **主 Agent** | 当前 Cursor 对话中的 Agent | **控制任务流**：解析用户意图；创建/定位任务；按顺序调用子 Agent 1（接口封装）→ 子 Agent 2（接口验证）；根据验证结果判断通过与否；验证失败时触发**自回归 Debug 循环**（将错误写入 prompt 再调子 Agent 1 或 2），**最多 3 轮**；通过或失败收尾。 |
| **子 Agent 1：接口封装** | `mcp_task` 启动 `generalPurpose` 或 `explore` | 按 [AGENTS.md](../AGENTS.md)、[SPEC.md](../SPEC.md)、[kernel_impl_guide.md](kernel_impl_guide.md) 实现 shared_lib kernel、wrapper、python_extension 绑定与测试文件骨架 |
| **子 Agent 2：接口验证** | `mcp_task` 启动 `generalPurpose` 或 `shell` | 按 [environment.md](../environment.md) 做环境准备；在 catlass_test 根目录执行 build.sh、pip 安装、**仅跑本任务对应测试**；返回构建/测试结果。失败时由主 Agent 用该结果触发 Debug 循环 |

---

## 2. 实现方式概览

- **子 Agent 之间不直接通信**，所有上下文由主 Agent 通过 **prompt** 传给子 Agent（子 Agent 无父会话对话历史）。
- **自回归**：主 Agent 先调封装子 Agent → 根据返回再调验证子 Agent；若测试失败，将错误输出写入下一轮 mcp_task 的 prompt，再调子 Agent 1（修改实现）或子 Agent 2（修正命令/重试），循环直到通过或达 3 轮/用户中止。
- **错误触发 Debug**：子 Agent 2 返回失败时，主 Agent 将错误输出写入下一次 mcp_task 的 prompt，调用子 Agent 1 做修复或子 Agent 2 重试；由主 Agent 的条件判断与 prompt 编排完成，无需子 Agent 间直接通信。演示见 [demo_autoregressive_runbook.md](demo_autoregressive_runbook.md) 第 6 节与任务 [demo-autoregressive-loop-debug.md](../tasks/demo-autoregressive-loop-debug.md)。
- 子 Agent 的 **description** 用简短短语（如「接口封装」「接口验证」），**prompt** 须写清：任务目标、仓库路径、需遵守的文档（SPEC、AGENTS.md、environment.md 等）、以及上一轮结果（验证失败时的错误输出与修复要求）。

---

## 3. 主 Agent 调用子 Agent 的示例逻辑

以下为伪代码式的流程，主 Agent 在对话中按此逻辑调用 `mcp_task` 即可。

```
1. 用户请求：「为 example X 做算子封装并跑通测试」

2. 主 Agent 创建或定位任务文件：.codex/tasks/add-xxx-operator.md

3. 自回归循环（由主 Agent 根据结果决定是否继续）：
   a) 调用子 Agent 1（算子接口封装）：
      - subagent_type: generalPurpose 或 explore
      - description: "算子接口封装"
      - prompt: 明确写出「根据 .codex/tasks/add-xxx-operator.md 与 torch_catlass_dev 的 SPEC、AGENTS.md、kernel_impl_guide 实现 shared_lib + python_extension 封装与测试文件骨架，路径以 torch_catlass_dev 为根」

   b) 主 Agent 拿到子 Agent 1 的返回（改了哪些文件、是否有未完成项）

   c) 调用子 Agent 2（接口验证）：
      - subagent_type: shell 或 generalPurpose
      - description: "接口验证"
      - prompt: 明确写出「在 catlass_test 根目录按 environment.md 2.1 做环境准备，执行 build.sh priv -o "算子名"、pip install、只跑本任务对应测试（如 pytest torch_catlass_dev/tests/xx.py）；返回完整构建/测试输出与是否通过」

   d) 主 Agent 根据子 Agent 2（接口验证）的返回：
      - 若验证通过：按 AGENTS.md 做任务收尾（勾选清单、移动任务到 .codex/done/），结束。
      - 若验证失败：进入自回归 Debug 循环——将错误输出写入下一轮 prompt，再调子 Agent 1（修改实现）或子 Agent 2（修正命令/重试），再回到 c)。**Debug 最多 3 轮**，若 3 轮后仍未通过则终止并做失败收尾。

4. 主 Agent 向用户汇报：任务完成或失败原因及后续建议。
```

---

## 4. mcp_task 的构建与参数

`mcp_task` 由**主 Agent** 在对话中调用，用于启动一个**子 Agent** 执行给定任务。子 Agent 执行完毕后会将结果返回给主 Agent。

### 4.1 参数说明

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| **description** | string | 是 | 任务的简短摘要（建议 3～5 个词），用于标识这次调用，例如 `"算子接口封装"`、`"Debug/测试"`。 |
| **prompt** | string | 是 | 发给子 Agent 的**完整任务描述**。子 Agent 看不到当前对话，因此这里必须写清：目标、仓库/路径、要遵守的文档、具体步骤，以及（若为第二轮）上一轮结果或错误信息。 |
| **subagent_type** | string | 是 | 子 Agent 类型，决定其能力和工具范围。见下表。 |
| **model** | string | 否 | 子 Agent 使用的模型。例如 `"fast"` 表示更快、成本更低的模型；不传则使用默认模型。 |
| **resume** | string | 否 | 若传入**之前某次调用的子 Agent ID**，则从该次执行恢复，继续未完成的工作（平台支持时）。 |
| **readonly** | boolean | 否 | 若为 `true`，子 Agent 以只读模式运行（不写文件、不执行会改动的操作），适合探查、分析类任务。 |
| **attachments** | array | 否 | 可选，传入文件路径数组（如视频等），供子 Agent 使用；具体支持格式以平台为准。 |

**subagent_type 取值：**

| 值 | 适用场景 |
|----|----------|
| **generalPurpose** | 通用多步任务：研究、搜代码、执行多步逻辑。适合「算子接口封装」或需要读规范、改多文件的场景。 |
| **explore** | 快速探索代码库：按模式找文件、搜关键词、回答「代码在哪里、怎么工作」。可指定 thoroughness：`quick` / `medium` / `very thorough`。适合先摸清项目结构再封装。 |
| **shell** | 以执行终端命令为主：git、构建、测试等。适合「Debug/测试」中跑 build.sh、pytest、分析日志。 |

### 4.2 调用示例（主 Agent 侧）

主 Agent 在对话中发起一次子 Agent 调用时，等价于构建如下结构（具体调用方式由 Cursor 的 mcp_task 工具决定，此处用概念形式表示）：

**示例 1：子 Agent 1（算子接口封装）**

```
mcp_task(
  description: "算子接口封装",
  prompt: """
    仓库根路径：catlass_test，算子相关代码在 torch_catlass_dev 下。
    任务：根据 torch_catlass_dev/.codex/tasks/add-matmul-gelu-operator.md 与
    SPEC.md、AGENTS.md、.codex/docs/kernel_impl_guide.md，实现 MatmulGelu 的
    shared_lib kernel、wrapper、python_extension 绑定，以及 tests/ 下符合
    .codex/docs/test_file_spec.md 的测试文件骨架。路径均以 torch_catlass_dev 为根。
  """,
  subagent_type: "generalPurpose"
)
```

**示例 2：子 Agent 2（接口验证）**

```
mcp_task(
  description: "接口验证",
  prompt: """
    工作目录：catlass_test 仓库根目录。
    1. 按 torch_catlass_dev/.codex/environment.md 第 2.1 节做环境准备（系统 Python + source CANN set_env.sh）。
    2. 执行：rm -rf output/priv；bash build.sh priv -o "MatmulGelu"；pip install output/priv/torch_catlass_dev-*.whl --force-reinstall。
    3. 只运行本任务对应测试：pytest torch_catlass_dev/tests/27_matmul_gelu.py。
    返回完整构建/测试终端输出，并明确说明是否通过。若失败，主 Agent 将根据该结果触发 Debug 循环。
  """,
  subagent_type: "shell"
)
```

**示例 3：恢复上次执行（resume）**

```
mcp_task(
  description: "继续 Debug",
  prompt: "在上一轮基础上，根据用户提供的错误信息继续修复并重新跑测试。",
  subagent_type: "generalPurpose",
  resume: "<上一轮返回的 agent_id>"
)
```

### 4.3 返回值与行为

- 子 Agent **执行结束后**会向主 Agent 返回**一条汇总结果**（例如：改了哪些文件、测试是否通过、错误摘要等）。该结果不会直接展示给用户，主 Agent 需要根据结果决定下一步（收尾、再调封装、再调 Debug 等），并向用户汇报。
- 若需**并行**执行多个子 Agent，可在同一轮中发起多次 `mcp_task`（例如同时启动一个 explore 和一个 shell），但子 Agent 之间不共享上下文，协作只能通过主 Agent 的后续 prompt 串联。
- 构建 `mcp_task` 时**没有**单独的「API 编写」步骤：主 Agent 在对话里按上述参数构造并调用即可，由 Cursor 平台完成子 Agent 的创建与调度。

---

## 5. 使用 mcp_task 时的约定

- **prompt 自洽**：子 Agent 看不到当前对话，prompt 须包含仓库根路径、任务文件路径、算子名/测试文件、以及（若为 Debug 轮）上一轮输出或错误信息。
- **单算子编译与测试范围**：按 [AGENTS.md](../AGENTS.md) 第 8.2 节，单算子编译后只跑本任务对应测试文件，在给「接口验证」子 Agent 的 prompt 中写清测试命令（如 `pytest torch_catlass_dev/tests/28_matmul_swish.py`）。
- **环境准备**：prompt 中须要求先按 `.codex/environment.md` 2.1 做环境准备再执行 build.sh。
- **resume**：子 Agent 执行被中断时，主 Agent 可用 `resume` 参数传入该子 Agent 的 ID 恢复执行（平台支持时）。

---

## 6. 与 AGENTS.md 的衔接

- 任务创建、收尾、失败归档按 [AGENTS.md](../AGENTS.md) 执行：主 Agent 负责创建/移动任务文件、勾选完成清单、失败时写「失败原因」并移入 `.codex/failed/`。
- 子 Agent 只负责实现或验证的执行，不移动任务文件；由主 Agent 汇总结果后完成收尾。

---

## 7. 相关文档与执行入口

- **主 Agent 执行步骤与启动方式**：[task_flow_runbook.md](task_flow_runbook.md)
- **规则配置**：[.cursor/rules/multi-agent-orchestration.mdc](../../.cursor/rules/multi-agent-orchestration.mdc) 在收到算子封装/验证类请求时采用本工作流。
