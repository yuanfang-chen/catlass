# Pybind 接口封装示例（pybind_interface）

本目录以 **matmul_add**（对应 example `03_matmul_add`，计算 `D = A×B + X`）为示例，给出将 catlass example 封装为 pybind/Torch 接口的完整参考代码。目录与仓库中实际路径对应关系如下：

| 本模板子目录 | 仓库中对应路径 |
|-------------|----------------|
| `shared_lib/` | `examples/shared_lib/src/kernels/`、`include/catlass_kernel.h` |
| `wrapper/` | `examples/python_extension/src/wrapper/`、`src/include/wrapper/` |
| `bindings/` | `examples/python_extension/src/bindings/` |
| `tests/` | `tests/test_python_extension.py` |

## 封装步骤与检查清单

1. **shared_lib**  
   - 在 `shared_lib/src/kernels/` 新增 `<op>.cpp`，从对应 example 抽核心（KernelInfo、与 example 一致的 Block/Kernel/Tiling）；需 ffts 时调用 `rtGetC2cCtrlAddr`，需 workspace 时用 `common.hpp` 的 `RunAdapter`。  
   - 在 `shared_lib/include/catlass_kernel.h` 中声明 `void <OpName>(const uint32_t blockNum, aclrtStream stream, const KernelInfo &kernelInfo);`  
   - 若 CMake 使用 `file(GLOB kernels/*.cpp)` 则无需改 CMakeLists。

2. **wrapper**  
   - 新增 `src/include/wrapper/<op>.h`、`src/wrapper/<op>.cpp`，实现 `XxxLike::GetKernelInfo`、`XxxLike::AllocOutput`。  
   - 在 `catlass_kernel_wrapper.h` 中声明 `Run<OpName>(...)`，在 `catlass_kernel_wrapper.cpp` 中实现：GetKernelInfo → AllocOutput → 若 kernel 需「输出缓冲先存某输入」则先 `output.copy_(tensor)` → `RUN_NPU_FUNC(<OpName>, ...)` → return output。

3. **bindings**  
   - 在 `pybind_bindings.cpp` 中 `m.def("<op_name>", &Run<OpName>, "");`  
   - 在 `torch_bindings.cpp` 中 `m.def("<op_name>(Tensor ...) -> Tensor");` 与 `m.impl("<op_name>", &Run<OpName>);`

4. **tests**  
   - 在 `tests/test_python_extension.py` 中增加用例，NPU 上与标杆 `assertRtolEqual`。

## 多输入且「输出指针 = 某输入」的情况

若 kernel 签名为「输出与某输入共用同一指针」（如 MatmulEpilogue 的 ptrC 既读 X 又写 D）：  
wrapper 中先 `output = AllocOutput(...)`，再将该输入拷到 output（如 `output.copy_(add)`），再调 kernel；GetKernelInfo 中校验该输入 shape 与输出一致。

## 示例文件说明

- `shared_lib/kernel_example.cpp`：matmul_add kernel 实现要点（与 `examples/shared_lib/src/kernels/matmul_add.cpp` 一致，供对照）。
- `shared_lib/catlass_kernel_h_snippet.txt`：在 `catlass_kernel.h` 中新增的声明片段。
- `wrapper/op_example.h`、`wrapper/op_example.cpp`：对应 matmul_add 的 wrapper 头文件与实现。
- `wrapper/run_op_in_catlass_kernel_wrapper.cpp`：在 `catlass_kernel_wrapper.cpp` 中新增的 `RunMatmulAdd` 实现片段。
- `bindings/pybind_snippet.cpp`、`bindings/torch_snippet.cpp`：在 pybind/torch 绑定中新增的注册片段。
- `tests/test_op_example.py`：单测示例（`test_matmul_add_pybind`）。

封装新算子时，可拷贝上述示例到仓库对应路径后，将 `matmul_add` / `MatmulAdd` / `MatmulAddLike` 替换为实际算子名并按需修改参数与校验逻辑。
