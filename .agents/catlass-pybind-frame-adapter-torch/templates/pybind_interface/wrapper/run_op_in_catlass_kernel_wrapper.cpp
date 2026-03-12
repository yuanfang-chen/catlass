/**
 * 示例：在 catlass_kernel_wrapper.cpp 中新增 RunMatmulAdd
 * 多输入且 kernel 要求「输出缓冲先存 add 再写结果」时，先 output.copy_(add) 再 RUN_NPU_FUNC。
 */
// 头文件中已声明：at::Tensor RunMatmulAdd(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &add, const std::string &outDType);

at::Tensor RunMatmulAdd(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &add,
                        const std::string &outDType) {
    KernelInfo kernelInfo = MatmulAddLike::GetKernelInfo(mat1, mat2, add, outDType);
    at::Tensor output = MatmulAddLike::AllocOutput(kernelInfo);
    output.copy_(add);  // kernel 内 ptrC 先读 X 再写 D，故先将 add 拷入 output
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    uint32_t aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    RUN_NPU_FUNC(MatmulAdd, aicCoreNum, stream, kernelInfo);
    return output;
}
