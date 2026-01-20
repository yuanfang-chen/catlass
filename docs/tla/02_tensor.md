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
GlobalTensor<float> A = ...;

// 缺省Coord, 默认为（0， 0）
// 推荐：使用 LayoutTag + (rows, cols) 构造（会自动携带 origin_shape=(rows, cols)）
auto w8xh16 = tla::MakeLayout<float, Catlass::layout::RowMajor>(8, 16);
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// 用户指定Coord
Tensor tensor_8x16 = MakeTensor(A, w8xh16, tla::MakeCoord(1, 5), Arch::PositionGM{});

// rank-1 VectorLayout 示例（一维向量）
auto v1024 = tla::MakeLayout<float, Catlass::layout::VectorLayout>(1024);
Tensor vec = MakeTensor(A, v1024, Arch::PositionGM{});
```

## Tensors 接口

TLA `Tensor` 提供获取相应特性的接口：

* `.data()`. 返回 `Tensor` 的内存。

* `.layout()`. 返回 `Tensor` 的 `layout`。

* `.coord()`. 返回 `Tensor` 的 `coord`。

* `.shape()`. 返回 `Tensor` 的 `shape`。

* `.stride()`. 返回 `Tensor` 的 `stride`。

* `.origin_shape()`. 返回 `Tensor` 的 `origin_shape`（实际逻辑形状）。

## 使用 `operator()` 进行索引与下划线切片（`tla::_`）

TLA `Tensor` 支持使用 `operator()` 进行索引，并支持用 `tla::_` 表达“整维切片”（full slice），从而返回一个 **子 Tensor 视图**（不拷贝数据）。

### 基本规则

- **无下划线**：`tensor(i, j, ...)` 返回一个 **BuiltinTensor**（更准确地说是 `tensor.data()[offset]` 的结果），其基址为该元素坐标对应的起始地址（而不是直接返回元素值）。
  - 等价语义：`tensor.data()[ tensor.layout()(tensor.coord() + coord_arg) ]`
- **带下划线**：`tensor(..., tla::_, ...)` 返回一个子 Tensor，子 Tensor 的维度由下划线所在的维度决定。
- **坐标仅支持“一层”**：coord 的每个维度必须是标量（或 `tla::_`），不支持嵌套 tuple 作为 coord 元素。
- **rank-1 便捷索引**：当张量 rank=1 时，允许 `tensor(i)`（标量）作为 `tensor(MakeCoord(i))` 的简写；对 rank>1 不支持标量索引。

### 输出 Tensor 的维度/布局

设输入张量 rank 为 \(R\)，在 coord 中出现的下划线维度索引集合为 \(\{d_0, d_1, ..., d_{k-1}\}\)（保持原顺序），则：

- 输出 Tensor 的 rank 为 \(k\)
- 输出 Tensor 的 `layout.shape()/stride()/origin_shape()` 为输入 layout 在这些维度上的投影（按 \(\{d_0..d_{k-1}\}\) 依次取出）
- 输出 Tensor 的 `coord()` 初始化为全 0

例如，对 3D 张量 `A(B,M,K)`：

```cpp
auto A2 = A3(b, tla::_, tla::_);  // 3D -> 2D，输出维度为 (M,K)
```

### `origin_shape` 的约束与越界语义

`origin_shape` 表示逻辑有效范围（用于 tail/边界处理）。对带下划线的 slicing：

- 对 **固定（非下划线）维度**，要求索引落在输入 `origin_shape` 内；否则该切片在逻辑上没有意义（可能落在 padding 区）。
- 当前实现对“越界”不做通用运行时裁剪/清空（避免引入分支与类型变化），因此 **越界固定索引属于未定义行为**（可能导致访问 padding 甚至非法地址）。

## 获取 TileTensor

### GetTile

`GetTile` 用于从父 tensor 上切出一个 tile **视图**（不拷贝数据）。其中 `coord` 是**元素坐标**：返回 tensor 的 `coord()` 会在父 tensor 的基础上加上该偏移；返回的 `layout()` 以 `tileShape` 指定 tile 的期望尺寸（rows/cols），并在需要时按父 layout 的结构转换成对应的 `shape()`；同时根据父 tensor 的 `origin_shape()` 自动裁剪新的 `origin_shape()` 来表达 tail tile（边界处的实际逻辑尺寸）。

**函数签名**

```cpp
template <class Tensor, class Coord, class Shape>
auto GetTile(Tensor const& tensor,
             Coord const& coord,   // 元素坐标（不是 tile 坐标），rank 与 tensor.rank 一致
             Shape const& shape);  // tileShape：用于内存布局计算的“期望尺寸”，rank 与 tensor.rank 一致
```

**约束**：

- 仅支持 `Tensor::rank == 1` 或 `Tensor::rank == 2`
- `coord` 与 `shape` 都必须为 **一层 tuple**（`depth==1`），并且 `rank(coord) == rank(shape) == Tensor::rank`

```cpp
auto w8xh16 = tla::MakeLayout<float, Catlass::layout::RowMajor>(8, 16);
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// coord 是元素坐标，GetTile 会自动处理边界情况
auto tensor_tile = GetTile(tensor_8x16, tla::MakeCoord(2, 4), MakeShape(4, 8));

// tensor_tile.layout().shape() 返回用于内存布局的尺寸 (4, 8)
// tensor_tile.layout().origin_shape() 返回实际逻辑尺寸（自动从父 tensor 计算）
```

对 rank-1 VectorLayout 也支持 `GetTile`：

```cpp
auto v1024 = tla::MakeLayout<float, Catlass::layout::VectorLayout>(1024);
Tensor vec = MakeTensor(A, v1024, Arch::PositionGM{});

// coord 是元素坐标（一维）
auto vec_tile = GetTile(vec, tla::MakeCoord(100u), tla::MakeShape(256u));
// vec_tile.layout().shape() == (256)
// vec_tile.layout().origin_shape() == (min(256, 1024-100))
```

### LocalTile

`LocalTile` 与 `GetTile` 类似，但它的输入坐标语义是 **tile 坐标**（不是元素坐标）。

- `tileCoord`：以 tile 为单位的坐标（第几个 tile）
- `tileShape`：tile 尺寸（元素个数），用于内存布局计算

`LocalTile` 会先把 tile 坐标换算成**元素坐标偏移**（各维度的 tile 下标乘以对应的 tile 尺寸），随后按 `GetTile` 的规则创建 tile 视图，并自动处理 tail tile：

- 近似等价：`LocalTile(t, tileCoord, tileShape) ≈ GetTile(t, tileCoord ⊙ tileShape, tileShape)`

**函数签名**
```cpp
template <class TensorT, class TileCoord, class TileShape>
auto LocalTile(TensorT const& tensor,
               TileCoord const& tileCoord,  // tile 单位坐标（不是元素坐标）
               TileShape const& tileShape); // 用于内存布局的 tile 尺寸
```

**使用示例**：
```cpp
// 从 GM tensor 创建 tile view
auto tensorTileA = tla::LocalTile(tensorA,
                                  tla::MakeCoord(0u, kLoopIdx),
                                  tla::MakeShape(Int<L1_TILE_M>{}, Int<L1_TILE_K>{}));

// tensorTileA.layout().shape() 返回用于内存布局的尺寸 (L1_TILE_M, L1_TILE_K)
// tensorTileA.layout().origin_shape() 返回实际逻辑尺寸（可能小于 shape）
```
对 rank-1 VectorLayout 也支持 `LocalTile`：

```cpp
auto v1024 = tla::MakeLayout<float, Catlass::layout::VectorLayout>(1024);
Tensor vec = MakeTensor(A, v1024, Arch::PositionGM{});

// tileCoord 是 tile 单位坐标；tileShape 是 tile 尺寸（元素数）
auto vec_tile2 = tla::LocalTile(vec, tla::MakeCoord(3u), tla::MakeShape(256u));
// 等价于 GetTile(vec, MakeCoord(3*256), MakeShape(256))
```

因此，从语义上看，`LocalTile` 等价于“把 `tileCoord` 先换算为元素偏移，再执行一次 `GetTile`”。它的优势是输入单位更贴近分块循环（按 tile 计数）。

## 创建类似的 Tensor

### MakeTensorLike

`MakeTensorLike` 用于创建一个“与 `likeTensor` 逻辑尺寸一致”的新 tensor 视图（通常指向一块新的 buffer）。它读取 `likeTensor.layout().origin_shape()` 得到逻辑尺寸：
- 若 likeTensor rank=2：得到 `(rows, cols)`
- 若 likeTensor rank=1：得到 `(len)`

用 `LayoutTagDst`（以及可选的 `ElementDst`）构造目标 layout（同时携带对应的 `origin_shape`），并将新 tensor 的 `coord` 初始化为全 0；新 tensor 的位置由传入的 `PositionType` 决定（如 `Arch::PositionL1{}`）。

> 注意：该接口要求 `builtinTensor` 的元素类型与目标元素类型一致（见实现中的 `static_assert`）。

**函数签名**：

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
```

**使用示例**：
```cpp
// 从 GM tile 创建 L1 tensor，逻辑尺寸取自 tensorTileA.layout().origin_shape()
auto tensorL1A = tla::MakeTensorLike<LayoutTagL1A>(
    l1ATensorList[l1ListId], 
    tensorTileA,  // 源 tensor（GM tile）
    Arch::PositionL1{}
);

// tensorL1A 的 layout.shape() 是 L1 格式的布局尺寸
// tensorL1A 的 layout.origin_shape() 与 tensorTileA 相同
```

**设计模式**：
在 block 层和 kernel 层，推荐使用以下模式：
1. 使用 `LocalTile` 创建 tile view，自动处理边界情况
2. 使用 `MakeTensorLike` 在不同位置创建 tensor，自动继承 `origin_shape`