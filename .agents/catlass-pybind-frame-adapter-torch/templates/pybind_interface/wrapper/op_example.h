/**
 * 示例：matmul_add wrapper 头文件
 * 实际位置：examples/python_extension/src/include/wrapper/matmul_add.h
 * 仅依赖 catlass_kernel.h 与 wrapper/common.h，勿包含 catlass_kernel_wrapper.h 避免循环依赖。
 */
#ifndef PY_EXT_MATMUL_ADD_H
#define PY_EXT_MATMUL_ADD_H

#include <torch/torch.h>
#include "catlass_kernel.h"
#include "wrapper/common.h"

namespace CatlassKernelWrapper::MatmulAddLike {
using namespace CatlassKernel;
using OutputType = at::Tensor;

OutputType AllocOutput(KernelInfo &kernelInfo);
KernelInfo GetKernelInfo(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &add,
                         const std::string &outDType);
} // namespace CatlassKernelWrapper::MatmulAddLike
#endif
