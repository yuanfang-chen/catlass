# MatmulFullLoadA Example Readme

## 功能说明

- 算子功能：在基础矩阵乘 \(C=A \times B\) 上引入 A 矩阵全载策略，将单个 L1TileShape 的 A 分块一次性搬入 L1，后续在 N 轴方向复用以减少 A 的搬运开销。
- 计算公式：
  $$
    C_{m,n} = \sum_{k} A_{m,k} \times B_{k,n}
  $$
- 当 <code>problemShape.M \leq L1TileShape::M</code> 时，使用常规 <code>GemmIdentityBlockSwizzle</code>；否则使用 <code>GemmIdentityBlockSwizzleL1FullLoad</code> 让分核任务连续，提升 A 全载复用率。

## 参数说明

### 运行参数
| 参数名 | 描述 | 约束 |
| --- | --- | --- |
| `m` | 矩阵 A 行数 | - |
| `n` | 矩阵 B 列数 | - |
| `k` | 矩阵 A 列数 / 矩阵 B 行数 | - |
| `deviceId` | NPU 卡 ID（默认 0） | 在设备的 NPU 有效范围内 |

### 模板参数
| 模板参数 | 描述 | 有效范围 |
| --- | --- | --- |
| `ElementA` | 矩阵 A 类型 | `fp16_t` |
| `ElementB` | 矩阵 B 类型 | `fp16_t` |
| `ElementC` | 输出矩阵类型 | `fp16_t` |
| `LayoutA` | 矩阵 A 排布 | `layout::RowMajor` |
| `LayoutB` | 矩阵 B 排布 | `layout::RowMajor` |
| `LayoutC` | 输出矩阵排布 | `layout::RowMajor` |

## 约束说明

### 参数类型映射表:
|ElementA|ElementB|ElementC|
|-|-|-|
|`fp16_t`|`fp16_t`|`float`|

- 仅在 A 分块能完全放入 L1 时启用全载，否则直接退出。判定公式：
  - <code>L1UsedSpace = L1TileShape::M \times k \times sizeof(fp16) + L1TileShape::K \times L1TileShape::N \times 2 \times sizeof(fp16)</code>
  - 需满足 <code>L1UsedSpace \leq ArchTag::L1_SIZE</code>，其中 <code>L1TileShape</code> 为 \(128 \times 256 \times 256\)。
- 当 <code>m &gt; L1TileShape::M</code> 时使用 <code>GemmIdentityBlockSwizzleL1FullLoad</code>，保证每个核处理的基本块连续。

## 代码组织
```
├── 25_matmul_full_loadA
│   ├── CMakeLists.txt       # CMake 编译文件
│   ├── README.md
│   └── matmul_full_loadA.cpp# 主程序
```

## 使用示例
1. 编译样例代码。
```
bash scripts/build.sh 25_matmul_full_loadA
```

2. 运行算子（需满足 L1 全载约束）。
```
cd output/bin
./25_matmul_full_loadA 256 512 1024 0
```
• 256：矩阵 m 轴  
• 512：矩阵 n 轴  
• 1024：矩阵 k 轴  
• 0：Device ID（可选，默认 0）

执行结果如下，说明样例执行成功。
```
Compare success.
```
