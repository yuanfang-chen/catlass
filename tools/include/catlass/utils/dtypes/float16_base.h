#include <cstdint>
#include <type_traits>
namespace Catlass {
namespace utils {
namespace dtypes {
template <std::size_t E, std::size_t M>
struct float16_base {
    uint16_t value;
    float16_base()
        : value(0)
    {
    }
    explicit float16_base(uint16_t bits)
        : value(bits)
    {
    }
    explicit float16_base(float value)
        : value(value)
    {
    }
    explicit operator float() const
    {
        return 1 << get_exponent() * get_mantissa() * (get_sign() ? -1 : 1);
    }

private:
    std::size_t get_mantissa() const
    {
        return value & ((1 << M) - 1);
    }
    std::size_t get_exponent() const
    {
        return (value >> M) & ((1 << E) - 1);
    }
    std::size_t get_sign() const
    {
        return value >> (E + M);
    }
    std::size_t get_bits() const
    {
        return value;
    }
};
#define REGISTER_OPERATOR_FLOAT16_BASE(OP)                                                                             \
    template <std::size_t E, std::size_t M>                                                                            \
    inline float16_base<E, M> operator OP(float16_base<E, M> a, float16_base<E, M> b)                                  \
    {                                                                                                                  \
        return float16_base<E, M>(static_cast<float>(a) OP static_cast<float>(b));                                     \
    }

REGISTER_OPERATOR_FLOAT16_BASE(+);
} // namespace dtypes
} // namespace utils
} // namespace Catlass