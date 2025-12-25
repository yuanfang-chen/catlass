# W4A8_Matmul_MSD_Per_Channel Example Readme

## 功能说明

- 算子功能：完成Int4（AscendC::int4b_t）类型的矩阵乘计算，包含perToken和perChannel级别的反量化系数以及偏置量

- 计算公式

$$

\text{out} = \left[
    (x @ \text{weight} \times \text{perChannelScale}) + bias
    \right\] \times \text{perTokenScale}

$$
其中x是矩阵乘的左矩阵，weight是右矩阵。

## 参数说明

以下是本样例的运行参数：
| 参数名 | 描述 | 约束 | 
| ----- | -------- | ------ | 
| `m` | 矩阵乘中左矩阵A的行（int4格式）| 须为偶数 | 
| `n` | 矩阵乘中右矩阵B的列 (int4格式）| 须为偶数 |
| `k` | 矩阵乘中左矩阵A的列<br>（也即右矩阵的行数） | - | 
| `deviceId` | 使用的NPU卡ID（默认0） | 在设备NPU有效范围内 | 

- 在`int8_t`格式下，左矩阵的形为`(m/2, k)`，右矩阵形为`(k, n/2)`
- 更多约束详见约束说明

样例涉及的关键模板参数如下:

| 模板参数 | 说明 | 有效范围 | 
| ----- | -------- | -------------- |
| `ElementA` | 左矩阵的数据类型 | `AscendC::int4b_t` | 
| `ElementB` | 右矩阵的数据类型 | `AscendC::int4b_t` |
| `ElementD` | 结果矩阵的数据类型 | `bfloat16_t` | 
| `LayoutA` | 左矩阵的排布方式 | `layout::RowMajor` | 
| `LayoutB` | 右矩阵的排布方式 | `layout::zN`  `layout::nZ` | 
| `LayoutD` | 结果矩阵的排布方式 | `layout::RowMajor` | 

## 约束说明
- m, n, k必须为偶数
- 当`LayoutB`为`layout::zN`时：
    - n需要能够整除64
    - k需要能够整除16
- 当`LayoutB`为`layout::nZ`时：
    - n需要能够整除16
    - k需要能够整除64

## 代码组织
```
├── 37_w4a4_matmul_msd_per_channel
│   ├── CMakeLists.txt # CMake编译文件
│   ├── gen_data.py
│   ├── w4a4_matmul_per_channel_msd.cpp
│   └── README.md
```
## 功能介绍
- 提供了W4A4量化模式下Matmul的实现，采用MSD方案(底层Int4硬件支持)；使用per channel和per token量化

## 使用示例
- 获取代码之后编译相应的算子可执行文件，可参考[quickstart](../../docs/quickstart.md#算子编译)   

- 执行`gen_data.py`，生成测试样例
 
- 执行算子

以下是一个完整的shell脚本示例
```
# 编译算子
bash scripts/build.sh 37_w4a4_matmul_per_channel_msd

# 生成测试数据
cd examples/37_w4a4_matmul_per_channel_msd/
# python gen_data.py <M> <N> <K>
python gen_data.py 256 512 1024
cd ../..

# 进行测试
cd output/bin/
./37_w4a4_matmul_per_channel_msd 256 512 1024 0
```

执行结果如下，说明精度比对成功。
```
Compare success.
```
