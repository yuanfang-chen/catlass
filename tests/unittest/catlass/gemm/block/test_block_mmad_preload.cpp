#include <acl/acl.h>
#include <gtest/gtest.h>

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm_coord.hpp"

#include "test_bed_preload.hpp"
using namespace Catlass;
using namespace Catlass::test;

TEST(BlockTest, block_mmad_preload_f32_f32_f32)
{
    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Preload<true, false>;
    using L1TileShape = GemmShape<128, 128, 256>;
    using L0TileShape = GemmShape<128, 128, 64>;
    using AType = Gemm::GemmType<float, layout::RowMajor>;
    using BType = Gemm::GemmType<float, layout::RowMajor>;
    using CType = Gemm::GemmType<float, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    EXPECT_TRUE(TestBedBlockMmadPreload<BlockMmad>().run());
}

// 两块（M 方向）连续计算：验证 preload 在 block 之间的预取路径
TEST(BlockTest, block_mmad_preload_two_blocks_m_f32_f32_f32)
{
    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2Preload<true, false>;
    using L1TileShape = GemmShape<128, 128, 256>;
    using L0TileShape = GemmShape<128, 128, 64>;
    using AType = Gemm::GemmType<float, layout::RowMajor>;
    using BType = Gemm::GemmType<float, layout::RowMajor>;
    using CType = Gemm::GemmType<float, layout::RowMajor>;
    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType>;
    EXPECT_TRUE(TestBedBlockMmadPreloadTwoBlocksM<BlockMmad>().run());
}
