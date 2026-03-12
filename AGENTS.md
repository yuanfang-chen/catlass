# AGENTS.md - CATLASS 开发指南

## 1. 项目概况

- 本项目是一个基于**昇腾Ascend AI处理器** + **AscendC编程语言** 的算子模板库。
- 基本信息：
  - 遵循C++17编程标准

## 2. 行为准则 (Boundaries)

- **允许：** 编写和重构 `src/` 目录下的 UI 组件和逻辑。
- **禁止：** 修改 `.github/workflows` 下的 CI/CD 配置。
- **注意：** 如果修改了 `package.json`，必须运行 `pnpm install` 并更新锁文件。
- 对`cpp``hpp``h`修改后，使用`.clang-format`进行格式化。
- 对其他文件的修改暂时不作格式化要求。

## 3. 编码规范

- **组件：** 所有新组件必须放在 `src/components` 下，并使用命名导出 (Named Exports)。
- **样式：** 严禁写行内样式 (style={{...}})，必须使用 Tailwind 类名。
- **测试：** 每增加一个 Utils 函数，必须在 `tests/` 目录下编写对应的单元测试。

## 4. 常用命令

- 启动开发服：`pnpm dev`
- 运行测试：`pnpm test:unit`
- 代码格式化：`pnpm format`
