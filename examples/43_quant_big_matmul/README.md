# BigMatmul Example Readme
## 代码组织
```
├── 43_quant_big_matmul
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── quant_big_matmul.cpp # 主文件
```
## 示例说明
该用例使用了L2层级切分+错位分核的scheduler，针对大case场景，可以提升L2 cache命中率，并减少多核间同地址冲突
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 43_quant_big_matmul
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./43_quant_big_matmul 256 512 1024 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```