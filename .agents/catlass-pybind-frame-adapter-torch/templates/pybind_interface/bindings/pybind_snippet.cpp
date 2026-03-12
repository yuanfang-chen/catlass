// 在 examples/python_extension/src/bindings/pybind_bindings.cpp 的 PYBIND11_MODULE 内追加：

m.def("matmul_add", &RunMatmulAdd, "");
