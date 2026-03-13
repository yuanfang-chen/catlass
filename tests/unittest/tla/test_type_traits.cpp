/**
 * TLA type_traits 单元测试
 * 测试 remove_cvref / remove_cvref_t、tuple_size / tuple_size_v 对 std::tuple 与 tla::tuple 的行为
 */
#include <gtest/gtest.h>

#include "tla/tuple.hpp"
#include "tla/type_traits.hpp"

using namespace tla;

// -----------------------------------------------------------------------------
// remove_cvref：去除引用与 cv 限定后得到纯类型
// 使用 ::type 形式，避免在 ASSERT 中直接写模板导致宏展开问题
// -----------------------------------------------------------------------------
TEST(tla_type_traits, remove_cvref)
{
    using T1 = remove_cvref<int>::type;
    using T2 = remove_cvref<int &>::type;
    using T3 = remove_cvref<int &&>::type;
    using T4 = remove_cvref<const int &>::type;
    ASSERT_TRUE((std::is_same<T1, int>::value));
    ASSERT_TRUE((std::is_same<T2, int>::value));
    ASSERT_TRUE((std::is_same<T3, int>::value));
    ASSERT_TRUE((std::is_same<T4, int>::value));
}

TEST(tla_type_traits, remove_cvref_t)
{
    using T1 = remove_cvref_t<int>;
    using T2 = remove_cvref_t<int &>;
    using T3 = remove_cvref_t<const int &>;
    ASSERT_TRUE((std::is_same<T1, int>::value));
    ASSERT_TRUE((std::is_same<T2, int>::value));
    ASSERT_TRUE((std::is_same<T3, int>::value));
}

// -----------------------------------------------------------------------------
// tuple_size_v 对 std::tuple：委托给 std::tuple_size
// -----------------------------------------------------------------------------
TEST(tla_type_traits, tuple_size_std_tuple)
{
    size_t size0 = tuple_size<std::tuple<>>::value;
    size_t size1 = tuple_size<std::tuple<int>>::value;
    size_t size2 = tuple_size<std::tuple<int, double>>::value;
    size_t size3 = tuple_size<std::tuple<int, double, char>>::value;
    EXPECT_EQ(size0, 0u);
    EXPECT_EQ(size1, 1u);
    EXPECT_EQ(size2, 2u);
    EXPECT_EQ(size3, 3u);
}

// -----------------------------------------------------------------------------
// tuple_size_v 对 tla::tuple：使用类型别名避免长模板参数列表触发宏
// -----------------------------------------------------------------------------
TEST(tla_type_traits, tuple_size_tla_tuple)
{
    size_t t_size0 = tuple_size<tla::tuple<>>::value;
    size_t t_size1 = tuple_size<tla::tuple<int>>::value;
    size_t t_size2 = tuple_size<tla::tuple<int, double>>::value;
    using T16 = tla::tuple<int, double, char, int, int, int, int, int, int, int, int, int, int, int, int, int>;
    size_t t_size16 = tuple_size<T16>::value;
    EXPECT_EQ(t_size0, 0u);
    EXPECT_EQ(t_size1, 1u);
    EXPECT_EQ(t_size2, 2u);
    EXPECT_EQ(t_size16, 16u);
}
