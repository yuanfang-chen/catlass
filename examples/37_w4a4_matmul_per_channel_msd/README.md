# W4A8_Matmul_MSD_Per_Channel Example Readme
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

## 约束限制
- n和k必须为偶数