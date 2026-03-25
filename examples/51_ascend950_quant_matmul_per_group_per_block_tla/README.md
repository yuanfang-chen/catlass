# MatmulFullLoadA Example Readme
## 代码组织
```
├── 51_ascend950_quant_matmul_pertile_tla
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── matmul_quant_pertile.cpp # 主文件
```
## 功能介绍


## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)，本用例为A5算子，编译时需加-DCATLASS_BISHENG_ARCH=a5
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 51_ascend950_quant_matmul_pertile_tla -DCATLASS_ARCH=3510
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./51_ascend950_quant_matmul_pertile_tla 128 128 128 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```
