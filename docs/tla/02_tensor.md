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

## 获取 TileTensor

### GetTile

提供一个 `GetTile` 接口获取 `Tensor` 的一片子tensor，会根据输入坐标对coord进行更新，根据新的Tile的shape变换layout（只是逻辑层面的数据组织形式），底层的数据实体不变更。

```cpp
Layout w8xh16 = MakeLayout(MakeShape(8, Int<16>{}), MakeStride(Int<16>{},Int< 1>{}));
Tensor tensor_8x16 = MakeTensor(A, w8xh16, Arch::PositionGM{});

auto tensor_tile = GetTile(tensor_8x16, tla::MakeCoord(2, 4), MakeShape(4, 8)); // (4,8):(_16,_1)
```

### local_tile

`local_tile` 是一个更强大的接口，用于从 tensor 中获取一个 tile，并自动处理边界情况（tail tile）。它返回的 tensor 的 `layout.shape()` 是名义尺寸（用于内存布局），而 `layout.origin_shape()` 是实际尺寸（可能小于名义尺寸）。

**函数签名**：
```cpp
template <class TensorT, class TileCoord, class TileShape>
auto local_tile(TensorT const& tensor, 
                TileCoord const& tileCoord,      // tile 单位坐标
                TileShape const& tileShapeNominal) // 名义 tile 尺寸
```

**核心特性**：
1. **自动边界处理**：自动计算 tail tile 的实际尺寸，处理边界情况
2. **双重尺寸信息**：
   - `layout.shape()`: 名义尺寸（用于内存布局）
   - `layout.origin_shape()`: 实际尺寸（用于逻辑计算）
3. **坐标转换**：自动处理 tile 坐标到元素坐标的转换

**使用示例**：
```cpp
// 从 GM tensor 创建 tile view
auto tensorTileA = tla::local_tile(tensorA,
                                   tla::MakeCoord(0u, kLoopIdx),
                                   tla::MakeShape(Int<L1_TILE_M>{}, Int<L1_TILE_K>{}));

// tensorTileA.layout().shape() 返回名义尺寸 (L1_TILE_M, L1_TILE_K)
// tensorTileA.layout().origin_shape() 返回实际尺寸（可能小于名义尺寸）
```

**注意**：`local_tile` 目前只支持 rank-2 的 tensor。

## 创建类似的 Tensor

### make_tensor_like

`make_tensor_like` 用于在不同内存位置（GM/L1/L0）创建具有相同逻辑尺寸的 tensor，同时保持各自的布局格式。它会自动从源 tensor 继承 `origin_shape`，无需手动传递。

**函数签名**（多个重载版本）：

```cpp
// 基础版本：显式指定 LayoutNominal
template <class BuiltinTensor, class LayoutNominal, class LikeTensor, class PositionType>
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LayoutNominal const& layoutNominal,  // 目标位置的 nominal layout
                      LikeTensor const& likeTensor,          // 源 tensor（继承其 origin_shape）
                      PositionType)

// 自动推断 LayoutTag
template <class ElementDst, class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
// 自动推断 ElementDst
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
```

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

// tensorL1A 的 layout.shape() 是 L1 格式的 nominal shape
// tensorL1A 的 layout.origin_shape() 与 tensorTileA 相同
```

**设计模式**：
在 block 层和 kernel 层，推荐使用以下模式：
1. 使用 `local_tile` 创建 tile view，自动处理边界情况
2. 使用 `make_tensor_like` 在不同位置创建 tensor，自动继承 `origin_shape`
3. 从 tensor 的 `origin_shape()` 获取实际尺寸，无需手动计算
