# QuantMatmulFullLoadA Example Readme
## 代码组织
```
├── 50_quant_matmul_full_loadA_tla
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── quant_matmul_full_loadA_tla.cpp # 主文件
```
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子

TODO: 目前只支持无Bias的情况

```
# 编译指定用例
bash scripts/build.sh 50_quant_matmul_full_loadA_tla
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./50_quant_matmul_full_loadA_tla 256 512 1024 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```