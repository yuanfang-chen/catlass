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
```

## Tensors 接口

TLA `Tensor` 提供获取相应特性的接口：

* `.data()`. 返回 `Tensor` 的内存。

* `.layout()`. 返回 `Tensor` 的 `layout`。

* `.coord()`. 返回 `Tensor` 的 `coord`。

* `.shape()`. 返回 `Tensor` 的 `shape`。

* `.stride()`. 返回 `Tensor` 的 `stride`。

* `.origin_shape()`. 返回 `Tensor` 的 `origin_shape`（实际逻辑形状）。

## 获取 TileTensor

### GetTile

`GetTile` 用于从父 tensor 上切出一个 tile **视图**（不拷贝数据）。其中 `coord` 是**元素坐标**：返回 tensor 的 `coord()` 会在父 tensor 的基础上加上该偏移；返回的 `layout()` 以 `tileShape` 指定 tile 的期望尺寸（rows/cols），并在需要时按父 layout 的结构转换成对应的 `shape()`；同时根据父 tensor 的 `origin_shape()` 自动裁剪新的 `origin_shape()` 来表达 tail tile（边界处的实际逻辑尺寸）。

```cpp
auto w8xh16 = tla::MakeLayout<float, Catlass::layout::RowMajor>(8, 16);
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// coord 是元素坐标，GetTile 会自动处理边界情况
auto tensor_tile = GetTile(tensor_8x16, tla::MakeCoord(2, 4), MakeShape(4, 8));

// tensor_tile.layout().shape() 返回用于内存布局的尺寸 (4, 8)
// tensor_tile.layout().origin_shape() 返回实际逻辑尺寸（自动从父 tensor 计算）
```

### local_tile

`local_tile` 与 `GetTile` 类似，但它的输入坐标语义是 **tile 坐标**（不是元素坐标）。

- `tileCoord`：以 tile 为单位的坐标（第几个 tile）
- `tileShape`：tile 尺寸（元素个数），用于内存布局计算

`local_tile` 会先把 tile 坐标换算成**元素坐标偏移**（各维度的 tile 下标乘以对应的 tile 尺寸），随后按 `GetTile` 的规则创建 tile 视图，并自动处理 tail tile。


**函数签名**：
```cpp
template <class TensorT, class TileCoord, class TileShape>
auto local_tile(TensorT const& tensor, 
                TileCoord const& tileCoord,      // tile 单位坐标
                TileShape const& tileShape)      // 用于内存布局的 tile 尺寸
```

**使用示例**：
```cpp
// 从 GM tensor 创建 tile view
auto tensorTileA = tla::local_tile(tensorA,
                                   tla::MakeCoord(0u, kLoopIdx),
                                   tla::MakeShape(Int<L1_TILE_M>{}, Int<L1_TILE_K>{}));

// tensorTileA.layout().shape() 返回用于内存布局的尺寸 (L1_TILE_M, L1_TILE_K)
// tensorTileA.layout().origin_shape() 返回实际逻辑尺寸（可能小于 shape）
```
**注意**：`local_tile` 目前只支持 rank-2 的 tensor。

因此，从语义上看，`local_tile` 等价于“把 `tileCoord` 先换算为元素偏移，再执行一次 `GetTile`”。它的优势是输入单位更贴近分块循环（按 tile 计数）。

## 创建类似的 Tensor

### make_tensor_like

`make_tensor_like` 用于创建一个“与 `likeTensor` 逻辑尺寸一致”的新 tensor 视图（通常指向一块新的 buffer）。它读取 `likeTensor.layout().origin_shape()` 得到 `(rows, cols)`，用 `LayoutTagDst`（以及可选的 `ElementDst`）构造目标 layout（同时携带对应的 `origin_shape`），并将新 tensor 的 `coord` 初始化为 `(0, 0)`；新 tensor 的位置由传入的 `PositionType` 决定（如 `Arch::PositionL1{}`）。

**函数签名**：

```cpp
// 从 LikeTensor::Element 推断 ElementDst
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
// 指定ElementDst（例如L0C场景）
template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType> 
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
```

**使用示例**：
```cpp
// 从 GM tile 创建 L1 tensor，逻辑尺寸取自 tensorTileA.layout().origin_shape()
auto tensorL1A = tla::make_tensor_like<LayoutTagL1A>(
    l1ATensorList[l1ListId], 
    tensorTileA,  // 源 tensor（GM tile）
    Arch::PositionL1{}
);

// tensorL1A 的 layout.shape() 是 L1 格式的布局尺寸
// tensorL1A 的 layout.origin_shape() 与 tensorTileA 相同
```

**设计模式**：
在 block 层和 kernel 层，推荐使用以下模式：
1. 使用 `local_tile` 创建 tile view，自动处理边界情况
2. 使用 `make_tensor_like` 在不同位置创建 tensor，自动继承 `origin_shape`