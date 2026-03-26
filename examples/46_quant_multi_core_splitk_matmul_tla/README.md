# QuantMultiCoreSplitkMatmulTla Example Readme
## 代码组织
```
├── 46_quant_multi_core_splitk_matmul_tla
│   ├── CMakeLists.txt     # CMake编译文件
│   ├── README.md
│   └── quant_multi_core_splitk_matmul_tla.cpp # 主文件
```
## 示例说明
该模板为量化多核切K模板，通过切分K，划分出更多的任务块，从而利用更多的计算核心，并使用了TLA相关抽象，故作相关示例说明。
## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)
- 执行算子
```
# 编译指定用例
bash scripts/build.sh 45_quant_multi_core_splitk_matmul_tla
cd output/bin
# 可执行文件名 |矩阵m轴|n轴|k轴|Device ID
# Device ID可选，默认为0
./45_quant_multi_core_splitk_matmul_tla 256 512 1024 0
```
执行结果如下，说明精度比对成功。
```
Compare success.
```
## 性能测试结果如下

性能和 12_quant_matmul 比较，优化点在于C矩阵较小时通过切K实现负载均衡，劣化点在于将反量化放在最后单独处理，没有cv融合掩盖，并增加了AIV的ReduceAdd动作完成K方向上累加

| M | N | K | 标杆耗时(us) | 耗时(us) | 加速比 | 
| -- | -- | ---- | ----- | ----- | ----- | 
| 128 |	256 |	1024 | 18.05 |	15.55 | 1.16 | 
| 128 |	256 |	2048 | 23.54 |	16.91 | 1.39 | 
| 128 |	256 |	4096 | 33.05 |	16.83 | 1.96 | 
| 128 |	256 |	8192 | 47.19 |	17.28 | 2.73 | 
| 128 |	256 |	16384 | 79.99 |	19.98 | 4.00 | 
| 256 |	512 |	16384 | 76.75 |	29.35 | 2.61 | 
| 256 |	1024 |	16384 | 77.35 |	48.51 | 1.59 | 

- 标杆为QuantMatmul算子。
- 统计耗时均为核函数总耗时，使用msprof工具得到。
- 上述测试例中A矩阵为layout::RowMajor排布方式，B矩阵为layout::ColumnMajor排布方式。
- 测试环境说明：NPU型号为910B3，CANN包版本为8.3.RC2。