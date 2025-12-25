# A2Fp8E4M3Matmul Example Readme

## 功能说明

- 算子功能：演示 FP8 E4M3（软实现）输入的矩阵乘，先将 FP8 数据伪量化为 FP16，再完成 GEMM 并输出 FP16。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
  $$
  其中 A、B 为 FP8（E4M3）格式存储，经伪量化后参与计算。

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵 A 的行数 | - |
| `n` | 矩阵 B 的列数 | - |
| `k` | 矩阵 A 的列数（矩阵 B 的行数） | - |
| `deviceId` | NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementPrologueA` | A 的输入（FP8 存储）类型 | `int8_t` |
| `ElementPrologueB` | B 的输入（FP8 存储）类型 | `int8_t` |
| `ElementA` | 伪量化后 A 的计算类型 | `fp16_t` |
| `ElementB` | 伪量化后 B 的计算类型 | `fp16_t` |
| `ElementC` | 累加类型 | `float` |
| `LayoutPrologueA` | A 的输入排布 | `layout::RowMajor` |
| `LayoutPrologueB` | B 的输入排布 | `layout::RowMajor` |
| `LayoutA` | 计算时 A 的排布 | `layout::RowMajor` |
| `LayoutB` | 计算时 B 的排布 | `layout::RowMajor` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementPrologueA|ElementPrologueB|ElementA|ElementB|ElementC|
|-|-|-|-|-|
|`int8_t`|`int8_t`|`fp16_t`|`fp16_t`|`float`|

- 可执行文件仅支持 <code>trans_a</code>、<code>trans_b</code> 均为 0 的场景，如需转置需修改源码中对应布局。
- 输入数据需要通过 <code>gen_data.py</code> 生成，包含 <code>input/a_8.bin</code>、<code>input/b_8.bin</code> 以及 <code>output/expected_data.bin</code>。
- 算子内部固定使用 <code>mScalar=2</code>、<code>nScalar=2</code> 与 <code>splitkLength=1024</code> 进行分片。

## 代码组织
```
├── 29_a2_fp8_e4m3_matmul
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   ├── gen_data.py      # 数据生成脚本
│   └── fp8_matmul.cpp   # 主程序
```

## 使用示例
1. 生成测试数据（在样例目录执行，trans 参数用于生成不同布局的输入）。
```
python3 gen_data.py 256 512 1024 0 0
```
• 256：m 轴  
• 512：n 轴  
• 1024：k 轴  
• 0 / 0：trans_a、trans_b

2. 编译样例代码。
```
bash scripts/build.sh 29_a2_fp8_e4m3_matmul
```

3. 运行算子。
```
cd output/bin
./29_a2_fp8_e4m3_matmul 256 512 1024 0
```

执行结果如下，说明样例执行成功。
```
Compare success.
```
