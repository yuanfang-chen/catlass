# shared_lib kernel 实现结构约定

本文档约定 **torch_catlass_dev/shared_lib/src/kernels/** 下各算子 kernel 的代码结构，供代理与维护者在新增或修改 kernel 时保持一致性与可扩展性。

---

## 1. 为何保留 KernelChooser 与 visit

- **结构统一**：与现有 kernel（如 single_core_splitk_matmul 等）保持同一套类型分发与布尔参数展开方式，便于阅读与维护。
- **便于扩展**：后续若需增加 dtype（如 bf16）、layout（如 transA/transB）或分支（如 M_GT_N），只需在现有框架下增加特化或类型组合，无需重写入口与分发逻辑。
- **不依赖“是否泛化”**：即使当前算子仅支持一种数据类型或一种转置组合，也建议保留 **visit（类型分发）** 与 **KernelChooser（布尔参数递归展开）** 的骨架，避免出现“只有一条分支的 if-else”或“裸调用无模板”的写法，以便与其它 kernel 风格一致。

---

## 2. 推荐结构（参考 single_core_splitk_matmul）

参考文件：[shared_lib/src/kernels/single_core_splitk_matmul.cpp](../../shared_lib/src/kernels/single_core_splitk_matmul.cpp)（约 153–211 行）。

1. **具体实现**  
   - 模板类（如 `XxxKernelCaller<InDType, OutDType, TransA, TransB, M_GT_N>`）内调用真正的 `XxxImpl<...>`，负责 layout 选择（如 `LayoutSelector`）和 kernel 调用。

2. **KernelChooser 特化**  
   - 在 `detail` 命名空间中为 `KernelChooser<std::tuple<InDType, OutDType>, BoolVariable<TransA, TransB, M_GT_N>>` 提供特化，在特化中调用上述 `XxxKernelCaller<...>::call(...)`。  
   - 这样由 `KernelChooser` 统一递归展开 `TransA`、`TransB`、`M_GT_N` 等布尔参数。

3. **类型组合**  
   - 在 `detail` 中用 `DEFINE_TYPE_COMBINATION_SUPPORTED(InTag, OutTag)` 等声明本 kernel 支持的类型组合（如 HalfTag/HalfTag、BFloat16Tag/BFloat16Tag），不支持的组合不定义即可。

4. **入口函数**  
   - 入口（如 `void SingleCoreSplitkMatmul(...)`）中：
     - 使用 **visit 模式**（如 `visitDataTypePair(kernelInfo.inputDataType, kernelInfo.outputDataType, lambda)`）按输入/输出数据类型分发；
     - 在 lambda 内根据 `kernelInfo` 计算布尔参数（如 `m_gt_n`），再调用 `detail::KernelChooser<...>::call(transA, transB, m_gt_n, blockNum, stream, kernelInfo)` 完成布尔展开；
     - 若 `visited == false`，抛出明确错误（如 `Unsupported type combination`）。

---

## 3. 与 .codex / AGENTS 的对应关系

- [.codex/SPEC.md](../SPEC.md) 的「5. 主要约定」中要求：shared_lib kernel 保留 KernelChooser 与 visit 结构，详见本文档。
- 代理在实现或修改 shared_lib kernel 时，应遵循本约定并在任务交付中保持与 [single_core_splitk_matmul.cpp](../../shared_lib/src/kernels/single_core_splitk_matmul.cpp) 一致的结构风格。

---

## 4. padding_splitk 类 kernel 的额外约定

封装与 example 22（22_padding_splitk_matmul）一致的 kernel 时：

- **aNeedPadding / bNeedPadding**：不在 KernelInfo 中由 wrapper 写入，而是**在 kernel 内根据 layout 与 align 固定计算**（与 example 22 第 58–64 行一致：`LayoutA layoutA{m,k}; LayoutB layoutB{k,n};` 后调用 `IsNeedPadding(layoutA, align)` / `IsNeedPadding(layoutB, align)`）。align 固定为 256。
- **输出类型与 CType**：example 22 的 hostC 为 fp16，故默认支持 **HalfTag, HalfTag**（float16 入、float16 出）；**CType 为 AB 矩阵乘的中间累加类型（fp32）**，ReduceAdd 将 fp32 累加结果写为 fp16 到 ptrC。
- **可扩展性（与 single_core_splitk_matmul 对齐）**：KernelChooser、KernelCaller、Impl 均使用 **InDType / OutDType** 模板参数，避免写死 `half, half`；visit 内用 `TagToType<decltype(inTag)>::type` / `TagToType<decltype(outTag)>::type` 得到 `InType`、`OutType` 后调用 `KernelChooser<std::tuple<InType, OutType>, BoolVariable<>>::call(...)`。新增类型组合时只需增加 `DEFINE_TYPE_COMBINATION_SUPPORTED` 并对 `PaddingSplitkMatmulImpl<InDType, OutDType, M_GT_N>` 特化或重载，无需重复写分发代码。
- **参考**：[shared_lib/src/kernels/padding_splitk_matmul.cpp](../../shared_lib/src/kernels/padding_splitk_matmul.cpp)、[shared_lib/src/kernels/single_core_splitk_matmul.cpp](../../shared_lib/src/kernels/single_core_splitk_matmul.cpp)（172–211 行 KernelChooser 与 visit 写法）。
