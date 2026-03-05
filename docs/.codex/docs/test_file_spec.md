# 测试文件规范（test_file_spec）

本文档规定 **torch_catlass_dev/tests/** 下与算子对应的 Python 测试文件中，**测试函数 docstring** 必须包含的结构化内容。代理在新增或修改测试时须按此规范编写，以便稳定生成接口说明与约束信息。约束部分不要求泛化，仅需与对应 example 的转置、数据类型一致即可。

**参考范例：** [tests/34_single_core_splitk_matmul.py](../../tests/34_single_core_splitk_matmul.py) 中 `test_single_core_splitk_matmul` 的 docstring。

---

## 1. 必须包含的 docstring 结构

每个测试函数（如 `test_xxx`）的 docstring 须包含以下**三个区块**（样例信息、接口参数/输出说明、约束信息），顺序固定。其中约束信息仅需与对应 example 的转置与数据类型一致，不做泛化要求。

### 1.1 样例信息

说明本测试对应的接口、标杆实现与模板库样例。

```
============================================================================
样例信息
============================================================================
接口: torch_catlass_dev.<算子名>
标杆: 自定义实现, <golden函数名> 或 简要说明
模板库样例: 
    - 样例路径: catlass-test/3rdparty/catlass_priv/examples/<编号>_<名称>/
    - Kernel: <Kernel 名称>
    - DispatchPolicy: <若适用>
```

- **接口**：Python 调用入口，如 `torch_catlass_dev.single_core_splitk_matmul`、`torch_catlass_dev.basic_matmul`。
- **标杆**：用于精度对比的参考实现（如 golden 函数名或「torch matmul + F.gelu」等）。
- **模板库样例**：对应 catlass_priv example 路径、Kernel 与（若适用）DispatchPolicy。

### 1.2 接口输入参数/输出说明

以表格形式列出接口参数与输出，便于查阅与生成文档。

```
============================================================================
接口输入参数/输出说明
============================================================================
| 参数名        | 类型     | 说明                                   | 数据类型/形状                      |
|-------------- |---------|----------------------------------------|-----------------------------------|
| mat1          | Tensor  | 输入矩阵A                               | torch.float16/bfloat16, shape=(m, k) |
| mat2          | Tensor  | 输入矩阵B                               | ... |
| outDType      | str     | 输出数据类型                            | "float16"/"bfloat16"   |
| transA        | bool    | A矩阵是否转置                           | ... |
| ...           | ...     | ...                                     | ... |
| 输出          | Tensor  | --                                     | 与outDType相同, shape=(m, n)      |

矩阵shape说明:
    - trans_a=False: A.shape = (m, k)
    - trans_a=True:  A.shape = (k, m)
    - trans_b=False: B.shape = (k, n)
    - trans_b=True:  B.shape = (n, k)
    - 输出shape = (m, n)
```

- 表格列：**参数名**、**类型**、**说明**、**数据类型/形状**。
- 输出单独一行，参数名可为「输出」。
- **矩阵shape说明**：用 bullet 明确 trans 与 shape 的对应关系及输出 shape。

### 1.3 约束信息

说明本测试所覆盖的、与对应 example 一致的约束，**不要求做泛化**，只需写明该 example 支持的**转置情况**与**数据类型**即可。

```
==========================================================
约束信息
==========================================================
| 参数名      | 约束说明                                   |
|----------- -|-------------------------------------------|
| trans_a     | 与 example 一致，如 True/False             |
| trans_b     | 与 example 一致，如 True/False             |
| 数据类型    | 与 example 一致，如 float16 输入输出        |
```

- 表格列：**参数名**、**约束说明**。
- 仅需覆盖该 example 实际支持的转置（trans_a/trans_b）与数据类型，无需列举泛化后的全部组合或额外约束。

### 1.4 Golden 输入构造：A_ori / B_ori 与 A / B 隔离

在涉及 **trans_a / trans_b** 的 matmul 类测试中，**标杆（golden）的输入必须始终使用规范、非转置形状**，与传入 kernel 的 A、B 隔离：

- **A_ori、B_ori**：仅用于构造数据和传给 golden，形状固定为**规范、非转置**（如 A_ori 为 (m, k)、B_ori 为 (k, n)），不随 trans_a/trans_b 改变。
- **A、B**：根据 trans_a/trans_b 由 A_ori、B_ori 派生后传入算子（如 trans_a 时 A = A_ori.permute(1, 0).contiguous()），与 A_ori/B_ori 分离。
- **Golden 函数**：只接收 A_ori、B_ori（及 trans_a、trans_b 若需签名一致）。**在计算时不对 A_ori、B_ori 做转置**：逻辑矩阵乘即为 `matmul(A_ori, B_ori)`，因为规范形状下 A_ori、B_ori 已是逻辑上的 (m,k)、(k,n)；trans_a/trans_b 仅影响「传给算子的 A、B 如何从 A_ori、B_ori 派生」，不参与 golden 内部计算。这样标杆侧始终用非转置的规范矩阵，与 kernel 输入张量的物理布局解耦。

**参考实现：** [tests/34_single_core_splitk_matmul.py](../../tests/34_single_core_splitk_matmul.py)（78–93 行 A_ori/B_ori 与 A/B 隔离、golden 仅用 A_ori/B_ori）；[tests/28_matmul_swish.py](../../tests/28_matmul_swish.py)（golden 内直接 matmul(A_ori, B_ori)+激活，不根据 trans 转置）。

### 1.5 矩阵 Layout 与传入约定（适用于所有 example）

测试侧传入算子的 **A、B 的存储形状与布局**必须与对应 example 的 **LayoutA、LayoutB** 一致；Golden 始终仅用 A_ori、B_ori（规范逻辑形状 (m,k)、(k,n)）计算 matmul(A_ori, B_ori)。下表覆盖常见 Layout 及测试侧约定，**所有 example 均按各自 example 的 Layout 选择对应行**。

| Layout 类型 | 测试侧传入算子的张量 | 接口说明（docstring） |
|-------------|----------------------|------------------------|
| **RowMajor** | 直接使用原张量，无需转置 | mat1 shape=(m,k)，mat2 shape=(k,n) |
| **ColumnMajor** | 转置通过 `.permute(1, 0).contiguous()` 实现 | mat2 写明「ColumnMajor 存储，shape=(n,k)」 |
| **zN** | 通过 `torch_npu.npu_format_cast(x, 29)` 转换 | mat1/mat2 写明「zN 布局」及实际 shape/stride 约定 |
| **nZ** | 通过 `torch_npu.npu_format_cast(x, 29)` 转换 | mat1/mat2 写明「nZ 布局」及实际 shape/stride 约定 |

- **通用原则**：A_ori、B_ori 仅用于 Golden，形状固定为 (m,k)、(k,n)；传入算子的 A、B 由 A_ori、B_ori 按 **example 的 LayoutA、LayoutB** 派生（ColumnMajor 时转置用 `.permute(1, 0).contiguous()`；zN/nZ 时用 `torch_npu.npu_format_cast(..., 29)`）。
- **padding 类 kernel**（如 22_padding_splitk_matmul）：aNeedPadding/bNeedPadding 在 kernel 内由 layout 与 align 计算，不通过 KernelInfo 传递；输出类型与 example 的 hostC 一致（如 fp16）。
- **参考**：RowMajor 见 [tests/28_matmul_swish.py](../../tests/28_matmul_swish.py)、[tests/27_matmul_gelu.py](../../tests/27_matmul_gelu.py)；ColumnMajor 见 [tests/22_padding_splitk_matmul.py](../../tests/22_padding_splitk_matmul.py)；zN/nZ 以对应 example 的 C++ 实现与 wrapper 为准。

---

## 2. 与任务/代理的对应关系

- **AGENTS.md「任务后要求」**：新增或更新的测试须符合本规范（含 1.4 Golden 输入构造约定）。
- **任务模板「测试与示例」**：运行命令含 `pip install` 前需先构建；测试文件 docstring 须符合本规范；涉及 trans 的 matmul 类测试须按 1.4 做 A_ori/B_ori 与 A/B 隔离。
- **具体任务（如 add-xxx-operator.md）**：在「测试」或「交付物」中写明：测试文件 docstring 须包含上述三部分（约束信息仅需与 example 的转置、数据类型一致，不做泛化），可参考 [tests/34_single_core_splitk_matmul.py](../../tests/34_single_core_splitk_matmul.py)；若有 trans_a/trans_b，golden 须始终使用非转置的 A_ori/B_ori，见 1.4。

按此规范编写后，生成的测试会稳定包含接口说明与约束信息，便于审查与后续扩展。
