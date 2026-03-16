# StridedBatchedMatmulTla Example Readme
## 代码组织
```
├── 44_strided_batched_matmul_tla
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── strided_batched_matmul_tla.cpp # 主文件
```
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 44_strided_batched_matmul_tla
cd output/bin
# 基本用法：可执行文件名 batch轴|m轴|n轴|k轴|Device ID
# Device ID 可选，默认为0
./44_strided_batched_matmul_tla 5 256 512 1024 0

# stride 定制（单位：elements）
# - lda/ldb/ldc：分别为 A(M,K)/B(K,N)/C(M,N) 的 leading dimension（RowMajor 下为行跨度）
# - strideA/strideB/strideC：batch 维度上相邻两矩阵的步长
#
# 只指定 lda/ldb/ldc（strideBatch 默认连续）
./44_strided_batched_matmul_tla 5 256 512 1024 0 1100 600 600
#
# 同时指定 batch stride（支持 batch 间 padding）
./44_strided_batched_matmul_tla 5 256 512 1024 0 1100 600 600 300000 400000 500000
```
执行结果如下，说明精度比对成功。
```
Compare success.
```