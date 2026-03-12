---
name: catlass-operator-precision-eval
description: 精度验证。进行精度验证，对比算子输出结果与标杆结果的偏差，分析精度异常原因，生成精度测试报告，确保算子精度满足需求要求。在跑精度测试、分析精度问题或出精度报告时使用。
---

# catlass 算子精度验证

## 测试规范

- 编写与 `tests/test_python_extension.py` 风格一致的测试文件：继承 `TestCase`（如 `torch_npu.testing.testcase.TestCase`），使用 `assertRtolEqual` 等做精度对比，在 NPU 上构造输入并与标杆实现（如 `torch.mm`、手写 golden）对比。
- 实现与标杆隔离的 Golden 输入构造（如需要可区分 A_ori/B_ori 与 A/B）。
- 与标杆实现进行精度对比。

## 验证步骤

- 运行对应测试文件，例如：在项目根目录执行 `pytest tests/test_python_extension.py` 或等价命令。
- 分析精度异常原因。
- 生成精度测试报告。

## 反模式

- 测试中未与标杆实现正确隔离或 Golden 输入构造不规范。
