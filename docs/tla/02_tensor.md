# TLA Tensors

这篇文档描述了CATLASS的TLA(Tensor Layout Abstraction)下的`Tensor`。

本质上，`Tensor` （张量）表示一个多维数组。Tensor 抽象了数组元素在内存中的组织方式与存储方式的细节。这使得用户能够编写通用的访问多维数组的算法，并可根据张量的特性（traits）对算法进行特化。如张量的depth、rank、layout、数据的类型、位置等。

`Tensor` 包含4个模板参数: `BuiltinTensor`、 `Layout`、 `Coord`、 `Position`。
关于 `Layout` 的描述, 请参考 [Layout](./01_layout.md)。

## BuiltinTensor 和 Position

`BuiltinTensor` 为AscendC内的 `GlobalTensor` 或者 `LocalTensor`，`Position` 为AscendC定义的各层级位置。相关使用参考AscendC文档。

## Tensor 构造

当前提供 `MakeTensor` 接口构造`Tensor`， 包含四个模板参数： `BuiltinTensor`、 `Layout`、 `Coord`、 `Position`。

有如下两种方式构造：

```cpp
using namespace tla;
GlobalTensor<float> A = ...;

// 缺省Coord, 默认为（0， 0）
Layout w8xh16 = MakeLayout(MakeShape(8, Int<16>{}), MakeStride(Int<16>{},Int<1>{}));
Layout w8xh16 = tla::MakeLayout<float, Catlass::layout::RowMajor>(8, 16); //另一种方式
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// 用户指定Coord
Tensor tensor_8x16 = MakeTensor(A, w8xh16, tla::MakeCoord(1, 5), Arch::PositionGM{});
```

## Tensors 接口

TLA `Tensor` 提供获取相应特性的接口：

* `.data()`. 返回 `Tensor` 的内存。

* `.layout()`. 返回 `Tensor` 的 `layout`。

* `.coord()`. 返回 `Tensor` 的 `coord`。

* `.shape()`. 返回 `Tensor` 的 `shape`。

* `.stride()`. 返回 `Tensor` 的 `stride`。

* `.origin_shape()`. 返回 `Tensor` 的 `origin_shape`。

* `(coord0, coord1, ...)/(coord_args)`. 返回 `Tensor` 的切片。

## 使用 `operator()` 进行索引与下划线切片（`tla::_`）

TLA `Tensor` 支持使用 `operator()` 进行索引，并支持用 `tla::_` 表达“整维切片”（full slice），从而返回一个 **子 Tensor 视图**。

### 基本规则

- **无下划线**：`tensor(i, j, ...)` 返回一个 **BuiltinTensor**（更准确地说是 `tensor.data()[offset]` 的结果），其基址为该元素坐标对应的起始地址（而不是直接返回元素值）。
  - 等价语义：`tensor.data()[ tensor.layout()(tensor.coord() + coord_arg) ]`
- **带下划线**：`tensor(..., tla::_, ...)` 返回一个子 Tensor，子 Tensor 的维度由下划线所在的维度决定，对提供坐标的维度进行索引，保留提供下划线的维度，返回新的Tensor。
- **coord坐标仅支持“一层”**：coord 的每个维度必须是标量（或 `tla::_`），不支持嵌套 tuple 作为 coord 元素。

### 输出 Tensor 的维度/布局

设输入张量 rank 为 \(R\)，在 coord 中出现的下划线维度索引集合为 \(\{d_0, d_1, ..., d_{k-1}\}\)（保持原顺序），则：

- 输出 Tensor 的 rank 为 \(k\)
- 输出 Tensor 的 `layout.shape()/stride()/origin_shape()` 为输入 layout 在这些维度上的投影（按 \(\{d_0..d_{k-1}\}\) 依次取出）
- 输出 Tensor 的 `coord()` 初始化为全 0

例如，对 3D 张量 `A(B,M,K)`：

```cpp
auto A2 = A3(b, tla::_, tla::_);  // 3D -> 2D，输出维度为 (M,K)
```

## 获取 TileTensor

### GetTile

`GetTile` 用于从父 tensor 上切出一个 tile **视图**（不拷贝数据）。其中 `coord` 是**元素坐标**：返回 tensor 的 `coord()` 会在父 tensor 的基础上加上该偏移；返回的 `layout()` 以 `tileShape` 指定 tile 的期望尺寸（rows/cols），并在需要时按父 layout 的结构转换成对应的 `shape()`；同时根据父 tensor 的 `origin_shape()` 自动裁剪新的 `origin_shape()` 来表达 tail tile（边界处的实际逻辑尺寸）。

```cpp
template <class Tensor, class Coord, class Shape>
auto GetTile(Tensor const& tensor,
             Coord const& coord,   // 元素坐标（不是 tile 坐标），rank 与 tensor.rank 一致
             Shape const& shape);  // tileShape：用于内存布局计算的“期望尺寸”，rank 与 tensor.rank 一致

using namespace tla;
auto w8xh16 = tla::MakeLayout<float, Catlass::layout::RowMajor>(8, 16);
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// coord 是元素坐标，GetTile 会自动处理边界情况
auto tensor_tile = GetTile(tensor_8x16, tla::MakeCoord(2, 4), MakeShape(4, 8));
```

**约束**：

- 支持`tensor.layout().depth == 1`
- 若 `tensor.layout().depth > 1`（fractal/nested 布局），当前 `GetTileLayout` 仅支持 `rank == 2`（即按 `(rows, cols)` 的 tileShape）
- `coord` 与 `shape` 都必须为 **一层 tuple**（`depth==1`），并且 `rank(coord) == rank(shape) == Tensor::rank`

**图示理解**：用一个 8x16 的 RowMajor 矩阵示意 `GetTile(t, coord=(2,4), tileShape=(4,8))` 取到的区域。

父 tensor（下图用线性 index 仅作可视化；真实地址映射由 layout 决定）：

```
(8,16) RowMajor
行\列:   0   1   2   3 |  4   5   6   7   8   9  10  11 | 12  13  14  15
       +---------------+--------------------------------+----------------+
 0     |  0   1   2   3 |  4   5   6   7   8   9  10  11 | 12  13  14  15
 1     | 16  17  18  19 | 20  21  22  23  24  25  26  27 | 28  29  30  31
       +---------------+--------------------------------+----------------+
 2     | 32  33  34  35 |[36  37  38  39  40  41  42  43]| 44  45  46  47
 3     | 48  49  50  51 |[52  53  54  55  56  57  58  59]| 60  61  62  63
 4     | 64  65  66  67 |[68  69  70  71  72  73  74  75]| 76  77  78  79
 5     | 80  81  82  83 |[84  85  86  87  88  89  90  91]| 92  93  94  95
       +---------------+--------------------------------+----------------+
 6     | 96  97  98  99 |100 101 102 103 104 105 106 107 |108 109 110 111
 7     |112 113 114 115 |116 117 118 119 120 121 122 123 |124 125 126 127
       +---------------+--------------------------------+----------------+

GetTile(coord=(2,4), tileShape=(4,8)) 选中区域：行 [2..5]、列 [4..11]（上图用 [ ] 标出）。

返回的 tile tensor：
- `tile.coord()` = `parent.coord()` + (2,4)
- `tile.layout().shape()` 表达“期望 tile 尺寸” (4,8)
- `tile.layout().origin_shape()` 表达“逻辑有效尺寸”（触边时会裁剪成 tail tile）
```

### LocalTile

`LocalTile` 与 `GetTile` 类似，但它的输入坐标语义是 **tile 坐标**（不是元素坐标）。

- `tileCoord`：以 tile 为单位的坐标（第几个 tile）
- `tileShape`：tile 尺寸（元素个数），用于内存布局计算

`LocalTile` 会先把 tile 坐标换算成**元素坐标偏移**（各维度的 tile 下标乘以对应的 tile 尺寸），随后按 `GetTile` 的规则创建 tile 视图，并自动处理 tail tile：

- 近似等价：`LocalTile(t, tileCoord, tileShape) ≈ GetTile(t, tileCoord ⊙ tileShape, tileShape)`

```cpp
template <class TensorT, class TileCoord, class TileShape>
auto LocalTile(TensorT const& tensor,
               TileCoord const& tileCoord,  // tile 单位坐标（不是元素坐标）
               TileShape const& tileShape); // 用于内存布局的 tile 尺寸
// 从 GM tensor 创建 tile view
auto tensorTileA = tla::LocalTile(tensorA,
                                  tla::MakeCoord(0u, kLoopIdx),
                                  tla::MakeShape(Int<L1_TILE_M>{}, Int<L1_TILE_K>{}));
```

**图示理解**：下面用 8x16 的例子说明 `LocalTile` 的“tile 坐标”和 `GetTile` 的“元素坐标”的区别。

设 `tileShape = (4,8)`，父 tensor 会被划分为 2x2 个 tile（按 tile 计数）：

```
父 tensor: (8,16)
tileShape: (4,8)

tile 网格（tileCoord = (tile_r, tile_c)）：
          tile_c=0          tile_c=1
       +----------------+----------------+
tile_r=0| rows[0..3]     | rows[0..3]     |
        | cols[0..7]     | cols[8..15]    |
       +----------------+----------------+
tile_r=1| rows[4..7]     | rows[4..7]     |
        | cols[0..7]     | cols[8..15]    |
       +----------------+----------------+

LocalTile(tileCoord=(1,0), tileShape=(4,8))
  => elementOffset = (1*4, 0*8) = (4,0)
  => 等价于 GetTile(coord=(4,0), tileShape=(4,8))
```

当父 tensor 的 `origin_shape` 不是 tileShape 的整倍数时，右/下边缘的 tile 会自动按边界裁剪origin_shape成真实有效范围：
因此，从语义上看，`LocalTile` 等价于“把 `tileCoord` 先换算为元素偏移，再执行一次 `GetTile`”。它的优势是输入单位更贴近分块循环（按 tile 计数），不需要自己手动进行乘法。

## 创建类似的 Tensor

### MakeTensorLike

`MakeTensorLike` 用于创建一个“与 `likeTensor` 逻辑尺寸一致”的新 tensor 视图（通常指向不同的内存scope，如从GM Tensor创建对应的L1 Tensor）。

它读取 `likeTensor.layout().origin_shape()` 得到逻辑尺寸：

例如，若 likeTensor rank=2：得到 `(rows, cols)`，使用MakeLayout<ElementDst, LayoutTagDst> 构造目标 layoutbase，也支持直接指定目标layoutbase，替换layoutbase中的origin_shape为likeTensor的origin_shape，并将新 tensor 的 `coord` 初始化为全 0；新 tensor 的位置由传入的 `PositionType` 决定（如 `Arch::PositionL1{}`）。

当前 `MakeTensorLike` 仅支持 `likeTensor.rank <= 2`。

```cpp
// 1) 从 LikeTensor::Element 推断 ElementDst（要求 BuiltinTensor::PrimType == LikeTensor::Element）
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
auto MakeTensorLike(BuiltinTensor const& builtinTensor,
                    LikeTensor const& likeTensor,
                    PositionType);

// 2) 指定 ElementDst（例如 L0C 场景使用 accumulator 类型）
template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType> 
auto MakeTensorLike(BuiltinTensor const& builtinTensor,
                    LikeTensor const& likeTensor,
                    PositionType);

// 3) 带 layoutBase：使用 layoutBase 的 shape/stride，但继承 likeTensor 的 origin_shape
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType, class LayoutBase>
auto MakeTensorLike(BuiltinTensor const& builtinTensor,
                    LikeTensor const& likeTensor,
                    PositionType,
                    LayoutBase const& layoutBase);

template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType, class LayoutBase>
auto MakeTensorLike(BuiltinTensor const& builtinTensor,
                    LikeTensor const& likeTensor,
                    PositionType,
                    LayoutBase const& layoutBase);

// 从 GM tile 创建 L1 tensor，逻辑尺寸取自 tensorTileA.layout().origin_shape()
auto tensorL1A = tla::MakeTensorLike<LayoutTagL1A>(
    l1ATensorList[l1ListId], 
    tensorTileA,  // 源 tensor（GM tile）
    Arch::PositionL1{}
);
// tensorL1A 的 layout.shape() 是 L1 格式的布局尺寸
// tensorL1A 的 layout.origin_shape() 与 tensorTileA 相同
```

在 block 层和 kernel 层，可以使用以下模式：
1. 使用 `LocalTile` 创建 tile view，自动处理边界情况
2. 使用 `MakeTensorLike` 在不同位置创建 tensor，自动继承 `origin_shape`
隐式处理尾块相关逻辑。