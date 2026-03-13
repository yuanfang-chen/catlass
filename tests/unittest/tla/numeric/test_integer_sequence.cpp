
/**
 * TLA numeric integer_sequence 单元测试
 * 测试 IntegerSequence、index_sequence、make_index_sequence、seq、make_seq、tuple_seq
 */
#include <gtest/gtest.h>

#include "tla/numeric/integer_sequence.hpp"
#include "tla/tuple.hpp"
#include "tla/type_traits.hpp"

using namespace tla;

// -----------------------------------------------------------------------------
// IntegerSequence<T, Ns...>：编译期整数序列，size() 为 Ns 的个数
// -----------------------------------------------------------------------------
TEST(tla_numeric_integer_sequence, IntegerSequence_size)
{
    using S0 = IntegerSequence<size_t>;
    EXPECT_EQ(S0::size(), 0u);

    using S3 = IntegerSequence<size_t, 0, 1, 2>;
    EXPECT_EQ(S3::size(), 3u);
}

// -----------------------------------------------------------------------------
// index_sequence<Ints...>：size_t 的整数序列别名
// -----------------------------------------------------------------------------
TEST(tla_numeric_integer_sequence, index_sequence)
{
    using S = index_sequence<0, 1, 2, 3>;
    EXPECT_EQ(S::size(), 4u);
}

// -----------------------------------------------------------------------------
// make_index_sequence<N>：生成 0..N-1 的 index_sequence
// -----------------------------------------------------------------------------
TEST(tla_numeric_integer_sequence, make_index_sequence)
{
    using S0 = make_index_sequence<0>;
    EXPECT_EQ(S0::size(), 0u);

    using S4 = make_index_sequence<4>;
    EXPECT_EQ(S4::size(), 4u);
}

// -----------------------------------------------------------------------------
// seq<Ints...> / make_seq<N>：int 序列的简写；用变量存 size 避免宏展开
// make_seq<N> 生成 0..N-1 的 int 序列；用变量存 size 避免宏展开
// -----------------------------------------------------------------------------
TEST(tla_numeric_integer_sequence, seq_and_make_seq)
{
    using S = seq<0, 1, 2>;
    size_t sz_s = S::size();
    EXPECT_EQ(sz_s, 3u);

    using M = make_seq<5>;
    size_t sz_m = M::size();
    EXPECT_EQ(sz_m, 4u);
}

// -----------------------------------------------------------------------------
// tuple_seq<Tuple>：根据 tuple 的元素个数生成 make_seq
// -----------------------------------------------------------------------------
TEST(tla_numeric_integer_sequence, tuple_seq)
{
    using T2 = tla::tuple<int, double>;
    using Seq = tuple_seq<T2>;
    size_t sz_seq = Seq::size();
    EXPECT_EQ(sz_seq, 2u);

    using T0 = tla::tuple<>;
    using Seq0 = tuple_seq<T0>;
    size_t sz_seq0 = Seq0::size();
    EXPECT_EQ(sz_seq0, 0u);
}
