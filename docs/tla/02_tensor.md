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
Layout w8xh16 = MakeLayout(MakeShape(8, Int<16>{}), MakeStride(Int<16>{},Int<1>{}));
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

* `.GetLoopCount<TILE_SIZE, DIM>()`. 计算给定 tile 大小和维度的循环次数，`DIM` 必须是 0 或 1（对于 rank-2 tensor）。

## 获取 TileTensor

### GetTile

提供一个 `GetTile` 接口获取 `Tensor` 的一片子tensor，会根据输入坐标对coord进行更新，根据新的Tile的shape变换layout（只是逻辑层面的数据组织形式），底层的数据实体不变更。

**核心特性**：
1. **自动边界处理**：自动从父 tensor 的 `origin_shape` 计算实际的 `origin_shape`，处理边界情况（tail tile）
2. **元素坐标**：`coord` 参数是元素坐标（element coordinate），不是 tile 坐标
3. **双重尺寸信息**：
   - `layout.shape()`: 用于内存布局的尺寸
   - `layout.origin_shape()`: 实际逻辑尺寸（可能小于 `shape`）

```cpp
Layout w8xh16 = MakeLayout(MakeShape(8, Int<16>{}), MakeStride(Int<16>{},Int< 1>{}));
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

// coord 是元素坐标，GetTile 会自动处理边界情况
auto tensor_tile = GetTile(tensor_8x16, tla::MakeCoord(2, 4), MakeShape(4, 8));

// tensor_tile.layout().shape() 返回用于内存布局的尺寸 (4, 8)
// tensor_tile.layout().origin_shape() 返回实际逻辑尺寸（自动从父 tensor 计算）
```

### local_tile

`local_tile` 是一个更强大的接口，用于从 tensor 中获取一个 tile，并自动处理边界情况（tail tile）。它返回的 tensor 的 `layout.shape()` 用于内存布局计算，而 `layout.origin_shape()` 是实际逻辑尺寸（可能小于 `layout.shape()`）。

**函数签名**：
```cpp
template <class TensorT, class TileCoord, class TileShape>
auto local_tile(TensorT const& tensor, 
                TileCoord const& tileCoord,      // tile 单位坐标
                TileShape const& tileShape)      // 用于内存布局的 tile 尺寸
```

**核心特性**：
1. **自动边界处理**：自动计算 tail tile 的实际尺寸，处理边界情况
2. **双重尺寸信息**：
   - `layout.shape()`: 用于内存布局的尺寸
   - `layout.origin_shape()`: 实际逻辑尺寸（用于逻辑计算）
3. **坐标转换**：自动处理 tile 坐标到元素坐标的转换

**使用示例**：
```cpp
// 从 GM tensor 创建 tile view
auto tensorTileA = tla::local_tile(tensorA,
                                   tla::MakeCoord(0u, kLoopIdx),
                                   tla::MakeShape(Int<L1_TILE_M>{}, Int<L1_TILE_K>{}));

// tensorTileA.layout().shape() 返回用于内存布局的尺寸 (L1_TILE_M, L1_TILE_K)
// tensorTileA.layout().origin_shape() 返回实际逻辑尺寸（可能小于 shape）
```

**占位符支持**：
- 使用 `tla::_` 表示从 tensor 的 `origin_shape` 自动推断该维度大小

**注意**：`local_tile` 目前只支持 rank-2 的 tensor。

## 创建类似的 Tensor

### make_tensor_like

`make_tensor_like` 用于在不同内存位置（GM/L1/L0）创建具有相同逻辑尺寸的 tensor，同时保持各自的布局格式。它会自动从源 tensor 继承 `origin_shape`，无需手动传递。

**函数签名**：

```cpp
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)

template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType>
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
```

**工作原理**：
目标 layout 根据 LayoutTagDst 构造，指定或从 LikeTensor::Element 推断 ElementDst，从 likeTensor 的 origin_shape 提取尺寸。

**核心特性**：
1. **自动继承**：自动从源 tensor 继承 `origin_shape`，无需手动传递
2. **布局转换**：支持在不同布局格式间转换（如 RowMajor → zN）
3. **位置无关**：可以在不同内存位置（GM/L1/L0）创建相同逻辑的 tensor

**使用示例**：
```cpp
// 从 GM tile 创建 L1 tensor，自动继承 origin_shape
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
3. 使用 `tensor.GetLoopCount<TILE_SIZE, DIM>()` 计算循环次数

**使用示例**：
```cpp
// 计算循环次数
uint32_t mPartLoop = tensorL0C.GetLoopCount<L0_TILE_M, 0>();  // dim 0 = M
uint32_t nPartLoop = tensorL0C.GetLoopCount<L0_TILE_N, 1>();  // dim 1 = N
uint32_t kTileCount = tensorA.GetLoopCount<L1_TILE_K, 1>();   // dim 1 = K
```
