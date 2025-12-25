# W4A8Matmul Example Readme

## 功能说明

- 算子功能：演示权重量化 4bit、激活 8bit 的矩阵乘，B 在执行时从 int4 解码为 int8，再按标量系数完成反量化后与 A 做 GEMM，输出 FP16。
- 计算公式：
  $$
    B' = \text{deqScalar} \times B_{\text{int8}}^{(\text{decode int4})},\quad
    C_{m,n} = \sum_{k} A^{(\text{int8})}_{m,k} \times B'_{k,n}
  $$

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵 A 的行数 | - |
| `n` | 矩阵 B 的列数 | 建议为偶数，便于 int4 打包 |
| `k` | 矩阵 A 的列数（矩阵 B 的行数） | 建议为偶数，便于 int4 打包 |
| `deviceId` | NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵 A 类型 | `int8_t` |
| `ElementPrologueB` | B 的 4bit 存储类型 | `AscendC::int4b_t` |
| `ElementB` | 解码后的 B 计算类型 | `int8_t` |
| `ElementC` | 输出类型 | `fp16_t` |
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` |
| `LayoutPrologueB` | B 的量化数据排布 | `layout::RowMajor` |
| `LayoutB` | 解码后的 B 排布 | `layout::RowMajor` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

## 约束说明
### 参数类型映射表:
|ElementA|ElementPrologueB|ElementB|ElementC|
|-|-|-|-|
|`int8_t`|`int4b_t`|`int8_t`|`fp16_t`|

- 仅支持非转置场景；权重/激活维度建议为偶数以避免 int4 打包填充。
- 数据需由 <code>gen_data.py</code> 生成，输入文件 <code>inputA.dat</code>（int8）、<code>inputB.dat</code>（int4 打包）以及 <code>expected.dat</code> 必须与运行形状匹配。

## 代码组织
```
├── 32_w4a8_matmul
│   ├── CMakeLists.txt   # CMake 编译文件
│   ├── README.md
│   ├── gen_data.py      # 数据生成脚本
│   └── w4a8.cpp         # 主程序
```

## 使用示例
1. 生成测试数据（在样例目录执行）。
```
python3 gen_data.py 256 512 1024
```
• 256：m 轴  
• 512：n 轴  
• 1024：k 轴

2. 编译样例代码。
```
bash scripts/build.sh 32_w4a8_matmul
```

3. 运行算子。
```
cd output/bin
./32_w4a8_matmul 256 512 1024 0
```

执行结果如下，说明样例执行成功。
```
Compare success.
```
