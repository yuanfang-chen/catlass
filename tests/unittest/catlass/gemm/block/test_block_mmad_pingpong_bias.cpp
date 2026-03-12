#include <acl/acl.h>
#include <gtest/gtest.h>

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/arch/arch.hpp"
#include "test_bed.hpp"
// namespace Catlass::Test {

// class BlockTest : public ::testing::Test {
//     void SetUp() override
//     {
//         aclrtStream stream{nullptr};
//         aclInit(nullptr);
//         aclrtSetDevice(1);
//         aclrtCreateStream(&stream_);
//     }
//     void TearDown() override
//     {
//         aclrtDestroyStream(stream_);
//         aclrtResetDevice(1);
//         aclFinalize();
//     }
//     aclError RunMmadWithShape(GemmCoord mmadShape){

//     }

// private:
//     aclrtStream stream_;
// };
//} // namespace Catlass::Test
// using namespace Catlass::Test;
using namespace Catlass;
TEST(BlockTest, block_mmad_pingpong_bias_f32_f32_f32){
    using ArchTag = Arch::AtlasA2;
    using DispatchPolicy = Gemm::MmadAtlasA2PingpongBias<true>;

    using L1TileShape = GemmShape<128, 64, 256>;
    using L0TileShape = GemmShape<128, 64, 64>;

    using AType = Gemm::GemmType<float, layout::RowMajor>;
    using BType = Gemm::GemmType<float, layout::RowMajor>;
    using CType = Gemm::GemmType<float, layout::RowMajor>;
    using BiasType = Gemm::GemmType<float, layout::VectorLayout>;

    using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, BiasType>;
    EXPECT_TRUE(TestBed<BlockMmad>().run());
}

// TEST(BlockTest, block_mmad_pingpong_bias_int8_int8_int32){
//     using ArchTag = Arch::AtlasA2;
//     using DispatchPolicy = Gemm::MmadAtlasA2PingpongBias<true>;

//     using L1TileShape = GemmShape<128, 64, 256>;
//     using L0TileShape = GemmShape<128, 64, 64>;

//     using AType = Gemm::GemmType<int8_t, layout::RowMajor>;
//     using BType = Gemm::GemmType<int8_t, layout::RowMajor>;
//     using CType = Gemm::GemmType<int32_t, layout::RowMajor>;
//     using BiasType = Gemm::GemmType<int32_t, layout::VectorLayout>;

//     using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, BiasType>;
//     EXPECT_TRUE(TestBed<BlockMmad>().run());
// }


// void test2(){
//         using ArchTag = Arch::AtlasA2;
//     using DispatchPolicy = Gemm::MmadAtlasA2PingpongBias<true>;

//     using L1TileShape = GemmShape<128, 256, 256>;
//     using L0TileShape = GemmShape<128, 256, 64>;

//     using AType = Gemm::GemmType<half, layout::RowMajor>;
//     using BType = Gemm::GemmType<half, layout::RowMajor>;
//     using CType = Gemm::GemmType<half, layout::RowMajor>;
//     using BiasType = Gemm::GemmType<half, layout::VectorLayout>;

//     using BlockMmad = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, BiasType>;
// TestBed<BlockMmad>().run();
// }