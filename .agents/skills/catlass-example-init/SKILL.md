---
name: catlass-example-init
description: 以问答方式引导用户创建新的 CATLASS example
---

# 以问答方式创建新 Example

通过多轮问答收集必要信息后再执行创建。**先问清再动手，不要假设用户已提供完整参数。**

## 问答流程

按下列顺序向用户提问。每次可问 1～2 个问题，收到回答后再问下一项；若用户一次性给出多项信息，则跳过已明确的部分。

### 1. Example 名称

- **提问**：新 example 的英文名称是什么？（将用于目录名和可执行文件名，建议小写+下划线，如 `my_custom_matmul`。）
- **校验**：仅允许小写字母、数字、下划线。得到后记为 `EXAMPLE_NAME`。

### 2. Example 类型

- **提问**：想编写什么样的矩阵乘类算子？请描述所需特性（如乘加、量化、分组等）。
- **注意**：
  - **灵活理解**：量化、分组等特性可以并存，需从用户描述中智能提取。用户未必给出结构化答案，要从回答中推断所需特性。同时，也可以从名称中推测。
  - **类型对照**：基础矩阵乘为 [m,k]×[k,n]→[m,n]；分组切 M 为 [m,k]@[g,k,n]→[g,m,n]；分组切 K 为 [m,k]@[k,n]→[g,m,n]；量化矩阵乘需乘上 scale[n] 与 per_token_scale[m]。根据用户信息从 `examples/` 下选取最接近的示例。
  - **参考示例**：
    - `00_basic_matmul`：基础矩阵乘，输入 [m,k]、[k,n]，输出 [m,n]。
    - `01_batched_matmul`：批量矩阵乘，输入 [b,m,k]、[b,k,n]，输出 [b,m,n]。
    - `02_grouped_matmul_slice_m`：分组矩阵乘（切 M），输入 [m,k]、[g,k,n]，输出 [g,m,n]。
    - `03_matmul_add`：矩阵乘加，输入 [m,k]、[k,n]，输出 [m,n]。
    - `05_grouped_matmul_slice_k`：分组矩阵乘（切 K），输入 [m,k]、[k,n]，输出 [g,m,n]。
  - **歧义处理**：若描述存在歧义，指出并追问，直到需求明确为止。

### 3. 算子输入输出与参数确认

- **输出**：根据上一步结论和选定的参考示例，列出算子输入输出及参数列表。
- **提问**：算子输入输出和参数分别是什么？
- **提示**：example 中不以传统 tensor 形式组织变量，而是将参数打散。以名为 `A` 的 tensor 为例，常见命名约定为：
  - `ElementA`：元素类型（如 half、float、int8）。
  - `LayoutA`：布局类型（如 `Catlass::layout::RowMajor`、`Catlass::layout::ColumnMajor`）。
  - `AType`：类型与布局的封装（如 `Gemm::GemmType<ElementA, LayoutA>`）。
  - `deviceA`：NPU 内存地址（如 `uint8_t *deviceA`）。
  - `hostA`：CPU 内存或列表（如 `std::vector<ElementA> hostA`）。
  - `layoutA`：数据布局实例（如 `layout::RowMajor::MakeLayout<ElementA>(m, k)`）。
  - `lengthA`：元素个数（如 `m * k`）。
  - `sizeA`：字节大小（如 `m * k * sizeof(ElementA)`）。
- **注意**：根据需求从 `examples/` 选取最接近的示例；若有可复用变量，可复用并加注释说明。

### 4. 确认

- **总结**：列出「目录名、主源文件名、算子类型、参考示例」。
- **提问**：以上信息无误的话，是否确认创建？

仅当用户明确确认（如「确认」「可以」「创建吧」）后，才执行下面的创建步骤。

## 创建步骤（确认后执行）

1. **创建目录**：`examples/999_<EXAMPLE_NAME>/`
2. **创建主源文件**：`examples/999_<EXAMPLE_NAME>/<EXAMPLE_NAME>.cpp`
   - 以参考示例的主 `.cpp`（如 `examples/00_basic_matmul/basic_matmul.cpp`）为模板，将可执行名及相关标识替换为 `999_<EXAMPLE_NAME>` 和 `<EXAMPLE_NAME>`。
   - 删去算子 kernel 的拼装与运行部分，用注释提示用户或其他 agent 编写算子 kernel 组装代码。
3. **创建 CMakeLists.txt**：`examples/999_<EXAMPLE_NAME>/CMakeLists.txt`
   - 参考示例的 `CMakeLists.txt`，将目标名改为 `999_<EXAMPLE_NAME>`，源文件改为 `<EXAMPLE_NAME>.cpp`，`OPTYPE` 改为用户选择的类型（如 `cube`）。
4. **注册到 examples**：在 `examples/CMakeLists.txt` 的 `EXAMPLE_ATLASA2` 列表中加入 `999_<EXAMPLE_NAME>`（格式与现有条目一致）。

创建完成后，简短说明已创建的文件及下一步（如：在对应目录内修改逻辑，或用项目脚本编译/运行）。
