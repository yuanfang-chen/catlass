/**
 * TLA int_tuple 单元测试
 * 测试 apply、rank、depth、Add、transform、多下标 get、max、Product
 */
#include <gtest/gtest.h>

#include "tla/int_tuple.hpp"
#include "tla/numeric/integral_constant.hpp"
#include "tla/tuple.hpp"

using namespace tla;

// -----------------------------------------------------------------------------
// apply(t, f)：将可调用对象 f 作用于元组 t 的每个元素，结果由 f 的返回值决定
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, apply)
{
    auto t = MakeTuple(1, 2, 3);
    int sum = 0;
    apply(t, [&sum](int a, int b, int c) { sum = a + b + c; });
    ASSERT_EQ(sum, 6);

    int product = apply(t, [](int a, int b, int c) { return a * b * c; });
    ASSERT_EQ(product, 6);
}

// -----------------------------------------------------------------------------
// rank：标量为 1；元组为元素个数；空元组为 0
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, rank)
{
    ASSERT_EQ(rank(Int<1>{}).value, 1);

    auto t = MakeTuple(Int<2>{}, Int<3>{});
    ASSERT_EQ(rank(t).value, 2);

    auto t0 = MakeTuple();
    ASSERT_EQ(rank(t0).value, 0);
}

// -----------------------------------------------------------------------------
// depth：标量为 0；一维元组为 1；嵌套元组为最大嵌套深度+1
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, depth)
{
    ASSERT_EQ(depth(Int<1>{}).value, 0);

    auto t = MakeTuple(Int<2>{}, Int<3>{});
    ASSERT_EQ(depth(t).value, 1);

    auto nested = MakeTuple(MakeTuple(Int<1>{}, Int<2>{}), MakeTuple(Int<3>{}));
    ASSERT_EQ(depth(nested).value, 2);
}

// -----------------------------------------------------------------------------
// Add：标量相加；元组逐元素相加（Int 类型）
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, Add_scalar)
{
    auto r = Add(Int<2>{}, Int<3>{});
    ASSERT_EQ(r.value, 5);
}

TEST(tla_int_tuple, Add_tuple)
{
    auto a = MakeTuple(Int<1>{}, Int<2>{}, Int<3>{});
    auto b = MakeTuple(Int<10>{}, Int<20>{}, Int<30>{});
    auto c = Add(a, b);
    ASSERT_EQ(get<0>(c).value, 11);
    ASSERT_EQ(get<1>(c).value, 22);
    ASSERT_EQ(get<2>(c).value, 33);
}

// -----------------------------------------------------------------------------
// transform(t0, t1, f)：逐元素二元函数 f，结果打包成新元组
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, transform)
{
    auto a = MakeTuple(1, 2, 3);
    auto b = MakeTuple(10, 20, 30);
    auto c = transform(a, b, [](int x, int y) { return x + y; });
    ASSERT_EQ(get<0>(c), 11);
    ASSERT_EQ(get<1>(c), 22);
    ASSERT_EQ(get<2>(c), 33);
}

// -----------------------------------------------------------------------------
// get<I0, I1, ...>：多下标访问嵌套元组
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, get_multi_index)
{
    auto t = MakeTuple(MakeTuple(1, 2), MakeTuple(3, 4));
    int v00 = get<0, 0>(t);
    int v01 = get<0, 1>(t);
    int v10 = get<1, 0>(t);
    int v11 = get<1, 1>(t);
    ASSERT_EQ(v00, 1);
    ASSERT_EQ(v01, 2);
    ASSERT_EQ(v10, 3);
    ASSERT_EQ(v11, 4);
}

// -----------------------------------------------------------------------------
// max：标量取自身；多值/元组取最大值
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, max)
{
    ASSERT_EQ(max(Int<5>{}).value, 5);
    ASSERT_EQ(max(Int<3>{}, Int<5>{}).value, 5);
    auto t = MakeTuple(Int<1>{}, Int<5>{}, Int<3>{});
    ASSERT_EQ(max(t).value, 5);
}

// -----------------------------------------------------------------------------
// Product：标量为自身；元组为各元素之积
// -----------------------------------------------------------------------------
TEST(tla_int_tuple, Product)
{
    Product prod;
    ASSERT_EQ(prod(Int<7>{}).value, 7);
    auto t = MakeTuple(Int<2>{}, Int<3>{}, Int<4>{});
    ASSERT_EQ(prod(t).value, 24);
}
