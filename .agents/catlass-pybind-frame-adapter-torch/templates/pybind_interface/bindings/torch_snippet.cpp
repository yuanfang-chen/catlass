// 在 examples/python_extension/src/bindings/torch_bindings.cpp 中：

// TORCH_LIBRARY(CatlassTorch, m) 内追加：
m.def("matmul_add(Tensor mat1, Tensor mat2, Tensor add, str c) -> Tensor");

// TORCH_LIBRARY_IMPL(CatlassTorch, NPU, m) 内追加：
m.impl("matmul_add", &RunMatmulAdd);
