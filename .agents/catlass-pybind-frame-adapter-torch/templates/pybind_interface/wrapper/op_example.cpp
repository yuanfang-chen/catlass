/**
 * 示例：matmul_add wrapper 实现
 * 实际位置：examples/python_extension/src/wrapper/matmul_add.cpp
 */
#include <torch/torch.h>
#include <sstream>
#include "catlass_kernel.h"
#include "wrapper/common.h"
#include "wrapper/matmul_add.h"

namespace CatlassKernelWrapper::MatmulAddLike {
using namespace CatlassKernel;
using OutputType = at::Tensor;

OutputType AllocOutput(KernelInfo &kernelInfo) {
    OutputType output =
        GetOutputTensor({kernelInfo.m, kernelInfo.n}, AclDtypeToTorchDtype(kernelInfo.outputDataType));
    kernelInfo.outputAddr.resize(1);
    kernelInfo.outputAddr[0] = static_cast<uint8_t *>(const_cast<void *>(output.storage().data()));
    return output;
}

KernelInfo GetKernelInfo(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &add,
                         const std::string &outDType) {
    KernelInfo kernelInfo;
    kernelInfo.inputAddr.resize(2);
    kernelInfo.inputAddr[0] = static_cast<uint8_t *>(mat1.data_ptr());
    kernelInfo.inputAddr[1] = static_cast<uint8_t *>(mat2.data_ptr());
    int64_t m = mat1.sizes().at(0), k1 = mat1.sizes().at(1), k2 = mat2.sizes().at(0), n = mat2.sizes().at(1);
    if (k1 != k2)
        throw std::runtime_error("mat1 and mat2 shapes cannot be multiplied");
    int64_t addRows = add.sizes().at(0), addCols = add.sizes().at(1);
    if (addRows != m || addCols != n)
        throw std::runtime_error("add shape must match matmul result shape (" + std::to_string(m) + "x" + std::to_string(n) + ")");
    kernelInfo.m = m;
    kernelInfo.k = k1;
    kernelInfo.n = n;
    kernelInfo.inputDataType = TorchDtypeToAclDtype(mat1.scalar_type());
    kernelInfo.outputDataType = TypeStrToAclDtype(outDType);
    TransposeStatus t1 = GetTransposeStatus(mat1), t2 = GetTransposeStatus(mat2);
    if (t1 == TransposeStatus::NON_CONTINUOUS) throw std::runtime_error("mat1 is not contiguous");
    if (t2 == TransposeStatus::NON_CONTINUOUS) throw std::runtime_error("mat2 is not contiguous");
    kernelInfo.transA = static_cast<bool>(t1);
    kernelInfo.transB = static_cast<bool>(t2);
    return kernelInfo;
}
} // namespace CatlassKernelWrapper::MatmulAddLike
