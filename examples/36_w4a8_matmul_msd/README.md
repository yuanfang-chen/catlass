# W4A8MatmulMSD Example Readme

## 功能说明

- 算子场景：权重与激活均为 4bit 量化的数据，利用多尺度（per-group & per-token）反量化系数恢复精度后执行矩阵乘。
- 计算流程概述：
  1. 将激活/权重 int4 解码为 int8。
  2. 按 <code>kGroupSize</code> 切分 K 轴，结合 per-group & per-channel scale 以及 per-token scale 进行反量化。
  3. 完成矩阵乘并累加 bias，输出融合后的结果。

## 参数说明

### 运行参数
（当前目录仅提供数据生成脚本，算子入口接入时可复用同名参数。）

| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `kGroupSize` | K 轴分组大小 | `k % kGroupSize == 0` |
| `m` | 矩阵 A 行数 | - |
| `n` | 矩阵 B 列数 | 需为偶数，建议 64 对齐以便打包 |
| `k` | 矩阵 A 列数/矩阵 B 行数 | 需为偶数，建议 16 对齐以便打包 |

### 模板参数
（根据数据格式推导的期望模板定义，实际算子可按需调整）

| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 激活解码后类型 | `int8_t`（由 int4 解码） |
| `ElementB` | 权重解码后类型 | `int8_t`（由 int4 解码） |
| `ElementC` | 输出/累加类型 | `fp16_t` 或 `float` |
| `LayoutA` | 激活排布 | `layout::nZ` |
| `LayoutB` | 权重排布 | `layout::nZ` |
| `LayoutC` | 输出排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`int8_t`|`int8_t`|`fp16_t`/`float`|

- 不支持转置（<code>transA</code>、<code>transB</code> 必须为 0）。
- <code>k</code> 与 <code>n</code> 需为偶数，且 <code>k % kGroupSize == 0</code>；建议 <code>k</code> 能被 16 整除、<code>n</code> 能被 64 整除以满足打包。

## 代码组织
```
├── 36_w4a8_matmul_msd
│   ├── gen_data.py   # 数据与标杆生成
│   └── README.md
```

## 使用示例
当前目录仅提供数据生成脚本，可结合生成的数据接入实际算子。

1. 生成测试数据（在样例目录执行）。
```
python3 gen_data.py 64 256 128 512
```
• 64：kGroupSize  
• 256：m 轴  
• 128：n 轴  
• 512：k 轴  

生成的 <code>data</code> 目录包含 <code>inputA.dat</code>、<code>inputB.dat</code>、<code>inputBias.dat</code>、<code>inputScale.dat</code>、<code>inputPerTokenScale.dat</code> 与 <code>expected.dat</code>，可用于后续算子校验。
