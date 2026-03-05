# 自回归任务流样例 — 如何运行

本文说明如何运行「主 Agent 控制两个子 Agent」的自回归流程演示。演示不修改业务代码，仅通过两次 mcp_task 调用验证流程。

---

## 1. 样例在做什么

| 步骤 | 执行者 | 动作 |
|------|--------|------|
| 1 | 主 Agent | 解析你的请求，决定调用两个子 Agent。 |
| 2 | 子 Agent 1（explore） | 在 `torch_catlass_dev/tests/` 下探索并列出前 5 个测试文件路径。 |
| 3 | 主 Agent | 收到子 Agent 1 的返回。 |
| 4 | 子 Agent 2（shell） | 在 catlass_test 根目录执行 `ls torch_catlass_dev/tests/*.py 2>/dev/null \| head -5`，返回终端输出。 |
| 5 | 主 Agent | 汇总两次返回，向你汇报。 |

---

## 2. 如何运行这个样例

### 方式一：在 Cursor 对话里用一句话触发（推荐）

在 **Cursor 的 Agent 对话** 中，输入下面这句（或意思相同的表述）：

```
请按 torch_catlass_dev/.codex/tasks/demo-autoregressive-flow.md 做自回归流程演示：先让子 Agent 1（explore）在 torch_catlass_dev/tests/ 下列出前 5 个 .py 测试文件，再让子 Agent 2（shell）在仓库根目录执行 ls torch_catlass_dev/tests/*.py 2>/dev/null | head -5 并返回输出，最后汇总两次结果向我汇报。
```

主 Agent 会：

1. 读取任务文件 `demo-autoregressive-flow.md`；
2. 调用 **mcp_task** 启动子 Agent 1（subagent_type: explore），prompt 中写明「在 catlass_test 的 torch_catlass_dev/tests/ 下列出前 5 个 .py 文件路径」；
3. 收到子 Agent 1 的返回后，再调用 **mcp_task** 启动子 Agent 2（subagent_type: shell），prompt 中写明「在 catlass_test 根目录执行 ls torch_catlass_dev/tests/*.py 2>/dev/null | head -5，返回完整终端输出」；
4. 汇总两次结果并回复你。

### 方式二：分步自己说

若你希望更细控制，可以分两步说：

1. 第一句：  
   「用子 Agent（explore）在 torch_catlass_dev/tests/ 下找前 5 个 .py 测试文件，把路径列表返回给我。」  
   → 主 Agent 会调用一次 mcp_task（explore），并把子 Agent 的返回转述给你。

2. 第二句：  
   「再用子 Agent（shell）在项目根目录执行：ls torch_catlass_dev/tests/*.py 2>/dev/null | head -5，把终端输出贴给我。」  
   → 主 Agent 会再调用一次 mcp_task（shell），并转述输出。

这样也能看到「主 Agent 依次调两个子 Agent」的效果，只是自回归的「根据上一步结果决定下一步」由你口述完成。

---

## 3. 运行环境与前置条件

- **Cursor**：已打开本仓库（catlass_test）且使用支持 **mcp_task** 的 Agent 会话。
- **仓库**：存在目录 `torch_catlass_dev/tests/` 及若干 `.py` 文件（本仓库已满足）。
- 无需安装依赖、无需执行 build；本演示不跑构建与 pytest。

---

## 4. 预期看到的结果

- 主 Agent 的回复中会包含：
  - 子 Agent 1 返回的「前 5 个测试文件路径」；
  - 子 Agent 2 返回的「ls …」命令的终端输出；
  - 主 Agent 对两次结果的简要汇总。

若某次 mcp_task 因环境或权限不可用，主 Agent 会说明原因并给出替代做法（例如直接由主 Agent 执行等价操作）。

---

## 5. 与正式算子封装流程的区别

| 项目 | 本演示 | 正式流程（见 multi_agent_workflow.md） |
|------|--------|----------------------------------------|
| 子 Agent 1 | explore，只列文件 | generalPurpose/explore，实现 kernel + wrapper + 绑定 + 测试骨架 |
| 子 Agent 2 | shell，只跑 ls | shell/generalPurpose，环境准备 + build.sh + pytest + 分析失败 |
| 自回归 | 无循环，只跑一轮两子 Agent | 根据测试结果决定是否再调封装或 Debug，直到通过或失败收尾 |
| 任务收尾 | 不移动任务、不勾选清单 | 按 AGENTS.md 移入 .codex/done/ 或 .codex/failed/ |

运行本演示熟悉流程后，即可用同一机制跑「算子封装 + Debug」的完整自回归流程。

---

## 6. 自回归循环（错误触发 Debug）— 能否实现与如何运行

### 6.1 能否实现「Agent 2 报错 → 触发 Agent 1 做 Debug」？

**可以。** 实现方式如下：

- 主 Agent 先调用**子 Agent 2**（例如 shell：执行 build / pytest / 某条命令）。
- 主 Agent 拿到子 Agent 2 的**完整返回**（包括终端输出、退出码或子 Agent 的结论）。
- 主 Agent **根据返回判断是否为「错误」**（例如输出中包含 "Error"、退出码非 0、或子 Agent 明确报告失败）。
- 若判定为错误，主 Agent **再调用子 Agent 1**，在 **prompt 中带上子 Agent 2 的错误输出**，要求子 Agent 1 扮演 **Debug**：分析原因、给出修复建议或定位相关代码。
- 可选：主 Agent 根据 Agent 1 的修复建议再调 Agent 2 重跑，形成多轮循环，直到成功或放弃。

子 Agent 之间不直接通信，**「错误结果触发 Debug」完全由主 Agent 的条件判断 + 第二次 mcp_task 的 prompt 内容实现**。

### 6.2 样例在做什么（错误触发 Debug 循环）

| 步骤 | 执行者 | 动作 |
|------|--------|------|
| 1 | 主 Agent | 调用子 Agent 2（shell），执行一条**会失败**的命令（例如 `ls torch_catlass_dev/tests/nonexistent_99.py 2>&1`）。 |
| 2 | 子 Agent 2 | 返回终端错误输出（如 "No such file or directory"）。 |
| 3 | 主 Agent | 判断为「错误」，决定触发 Debug。 |
| 4 | 主 Agent | 调用子 Agent 1（generalPurpose），prompt 中粘贴 Agent 2 的错误输出，要求分析原因并给出修复建议。 |
| 5 | 子 Agent 1 | 返回对错误的分析与建议（例如「文件不存在，请检查路径或创建文件」）。 |
| 6 | 主 Agent | 汇总：Agent 2 的错误结果 + Agent 1 的 Debug 分析，向用户汇报。 |

### 6.3 如何运行「错误触发 Debug」样例

在 **Cursor 的 Agent 对话** 中，输入下面这句（或意思相同的表述）：

```
请按 torch_catlass_dev/.codex/tasks/demo-autoregressive-loop-debug.md 做自回归循环演示：先让子 Agent 2（shell）在仓库根目录执行 ls torch_catlass_dev/tests/nonexistent_99.py 2>&1（故意制造失败），若得到错误输出则触发子 Agent 1（generalPurpose）做 Debug：把 Agent 2 的错误输出写进 prompt，让 Agent 1 分析原因并给出修复建议，最后汇总 Agent 2 的错误与 Agent 1 的 Debug 结果向我汇报。
```

主 Agent 会：

1. 调用 **mcp_task** 启动子 Agent 2（shell），执行上述命令，得到错误输出；
2. 判定为错误后，调用 **mcp_task** 启动子 Agent 1（generalPurpose），prompt 中包含该错误输出并要求分析 + 修复建议；
3. 汇总两次结果并回复你。

### 6.4 预期看到的结果

- 子 Agent 2：终端输出类似 `ls: cannot access '...nonexistent_99.py': No such file or directory`（或等价信息）。
- 子 Agent 1：对「文件不存在」类错误的简要分析及修复建议（如检查路径、确认文件名等）。
- 主 Agent：上述两者 + 一句「因 Agent 2 报错，已触发 Agent 1 做 Debug」的汇总说明。
