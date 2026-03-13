#include <gtest/gtest.h>

// namespace catlass {

// TEST(DtypesTest, Bfloat16Basic)
// {
//     // Test construction
//     bfloat16 b1(1.5f);
//     bfloat16 b2(2.5f);
    
//     // Test addition
//     bfloat16 b3 = b1 + b2;
//     EXPECT_FLOAT_EQ(static_cast<float>(b3), 4.0f);
    
//     // Test subtraction
//     bfloat16 b4 = b2 - b1;
//     EXPECT_FLOAT_EQ(static_cast<float>(b4), 1.0f);
    
//     // Test multiplication
//     bfloat16 b5 = b1 * b2;
//     EXPECT_FLOAT_EQ(static_cast<float>(b5), 3.75f);
    
//     // Test division
//     bfloat16 b6 = b2 / b1;
//     EXPECT_FLOAT_EQ(static_cast<float>(b6), 1.6666666f);
    
//     // Test size
//     EXPECT_EQ(sizeof(bfloat16), 2u);
// }

// TEST(DtypesTest, Bfloat16Comparison)
// {
//     bfloat16 b1(1.0f);
//     bfloat16 b2(2.0f);
//     bfloat16 b3(1.0f);
    
//     EXPECT_EQ(b1, b3);
//     EXPECT_NE(b1, b2);
// }

// TEST(DtypesTest, Float8E4M3FnBasic)
// {
//     // Test construction
//     float8_e4m3fn f1(1.5f);
//     float8_e4m3fn f2(2.5f);
    
//     // Test addition
//     float8_e4m3fn f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e4m3fn), 1u);
// }

// TEST(DtypesTest, Float8E5M2Basic)
// {
//     // Test construction
//     float8_e5m2 f1(1.5f);
//     float8_e5m2 f2(2.5f);
    
//     // Test addition
//     float8_e5m2 f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e5m2), 1u);
// }

// TEST(DtypesTest, Float8E4M3FnuzBasic)
// {
//     // Test construction
//     float8_e4m3fnuz f1(1.5f);
//     float8_e4m3fnuz f2(2.5f);
    
//     // Test addition
//     float8_e4m3fnuz f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e4m3fnuz), 1u);
// }

// TEST(DtypesTest, Float8E5M2FnuzBasic)
// {
//     // Test construction
//     float8_e5m2fnuz f1(1.5f);
//     float8_e5m2fnuz f2(2.5f);
    
//     // Test addition
//     float8_e5m2fnuz f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e5m2fnuz), 1u);
// }

// TEST(DtypesTest, Float8E3M4Basic)
// {
//     // Test construction
//     float8_e3m4 f1(1.5f);
//     float8_e3m4 f2(2.5f);
    
//     // Test addition
//     float8_e3m4 f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e3m4), 1u);
// }

// TEST(DtypesTest, Float8E4M3Basic)
// {
//     // Test construction
//     float8_e4m3 f1(1.5f);
//     float8_e4m3 f2(2.5f);
    
//     // Test addition
//     float8_e4m3 f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e4m3), 1u);
// }

// TEST(DtypesTest, Float8E4M3B11FnuzBasic)
// {
//     // Test construction
//     float8_e4m3b11fnuz f1(1.5f);
//     float8_e4m3b11fnuz f2(2.5f);
    
//     // Test addition
//     float8_e4m3b11fnuz f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e4m3b11fnuz), 1u);
// }

// TEST(DtypesTest, Float8E8M0FnuBasic)
// {
//     // Test construction
//     float8_e8m0fnu f1(1.5f);
//     float8_e8m0fnu f2(2.5f);
    
//     // Test addition
//     float8_e8m0fnu f3 = f1 + f2;
    
//     // Test size
//     EXPECT_EQ(sizeof(float8_e8m0fnu), 1u);
// }

// // TEST(DtypesTest, HalfAlias)
// // {
// //     // Test that half is an alias for bfloat16
// //     half h1(1.5f);
// //     half h2(2.5f);
// //     half h3 = h1 + h2;
    
// //     EXPECT_FLOAT_EQ(static_cast<float>(h3), 4.0f);
// //     EXPECT_EQ(sizeof(half), 2u);
// // }

// // TEST(DtypesTest, TypeConversions)
// // {
// //     // Test conversions between different types
// //     bfloat16 b(2.5f);
// //     float8_e4m3fn f(static_cast<float>(b));
    
// //     // Test conversion back to float
// //     float f_val = static_cast<float>(f);
// //     EXPECT_TRUE(std::isfinite(f_val));
// // }

// } // namespace catlass
