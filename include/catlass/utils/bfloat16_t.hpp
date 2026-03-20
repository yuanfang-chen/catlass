/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_BFLOAT16_T_HPP
#define CATLASS_BFLOAT16_T_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <istream>
#include <limits>
#include <ostream>
#include <type_traits>

namespace Catlass {
namespace utils {

/// Host-side bfloat16 (1 sign, 8 exponent, 7 mantissa). Layout matches device __bf16.
/// Header-only, trivially copyable, usable like a native floating type.
struct bfloat16_t {
    uint16_t bits = 0;

    bfloat16_t() = default;
    bfloat16_t(const bfloat16_t &) = default;
    bfloat16_t(bfloat16_t &&) = default;
    bfloat16_t &operator=(const bfloat16_t &) = default;
    bfloat16_t &operator=(bfloat16_t &&) = default;

    explicit bfloat16_t(float f)
    {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(float));
        bits = static_cast<uint16_t>(u >> 16);
    }

    explicit bfloat16_t(double d)
        : bfloat16_t(static_cast<float>(d))
    {
    }

    operator float() const
    {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }

    // --- Comparison (supports mixed comparison with float via conversion) ---
    bool operator<(const bfloat16_t &other) const
    {
        return static_cast<float>(*this) < static_cast<float>(other);
    }
    bool operator>(const bfloat16_t &other) const
    {
        return static_cast<float>(*this) > static_cast<float>(other);
    }
    bool operator<=(const bfloat16_t &other) const
    {
        return static_cast<float>(*this) <= static_cast<float>(other);
    }
    bool operator>=(const bfloat16_t &other) const
    {
        return static_cast<float>(*this) >= static_cast<float>(other);
    }
    bool operator==(const bfloat16_t &other) const
    {
        return bits == other.bits;
    }
    bool operator!=(const bfloat16_t &other) const
    {
        return bits != other.bits;
    }

    // --- Arithmetic ---
    bfloat16_t operator+() const
    {
        return *this;
    }
    bfloat16_t operator-() const
    {
        return bfloat16_t(-static_cast<float>(*this));
    }

    bfloat16_t operator+(const bfloat16_t &other) const
    {
        return bfloat16_t(static_cast<float>(*this) + static_cast<float>(other));
    }
    bfloat16_t operator-(const bfloat16_t &other) const
    {
        return bfloat16_t(static_cast<float>(*this) - static_cast<float>(other));
    }
    bfloat16_t operator*(const bfloat16_t &other) const
    {
        return bfloat16_t(static_cast<float>(*this) * static_cast<float>(other));
    }
    bfloat16_t operator/(const bfloat16_t &other) const
    {
        return bfloat16_t(static_cast<float>(*this) / static_cast<float>(other));
    }

    bfloat16_t &operator+=(const bfloat16_t &other)
    {
        *this = *this + other;
        return *this;
    }
    bfloat16_t &operator-=(const bfloat16_t &other)
    {
        *this = *this - other;
        return *this;
    }
    bfloat16_t &operator*=(const bfloat16_t &other)
    {
        *this = *this * other;
        return *this;
    }
    bfloat16_t &operator/=(const bfloat16_t &other)
    {
        *this = *this / other;
        return *this;
    }

    static constexpr bfloat16_t from_bits(uint16_t b)
    {
        bfloat16_t r;
        r.bits = b;
        return r;
    }
};

inline std::ostream &operator<<(std::ostream &os, bfloat16_t v)
{
    return os << static_cast<float>(v);
}
inline std::istream &operator>>(std::istream &is, bfloat16_t &v)
{
    float f;
    if (is >> f)
        v = bfloat16_t(f);
    return is;
}

} // namespace utils
} // namespace Catlass

namespace std {
template <>
struct is_floating_point<Catlass::utils::bfloat16_t> : std::true_type {};

// --- cmath overloads (same set as float) ---
inline Catlass::utils::bfloat16_t abs(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::fabs(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t fabs(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::fabs(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t sqrt(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::sqrt(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t sin(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::sin(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t cos(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::cos(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t tan(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::tan(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t exp(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::exp(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t log(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::log(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t log10(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::log10(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t pow(Catlass::utils::bfloat16_t base, Catlass::utils::bfloat16_t exp)
{
    return Catlass::utils::bfloat16_t(std::pow(static_cast<float>(base), static_cast<float>(exp)));
}
inline Catlass::utils::bfloat16_t floor(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::floor(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t ceil(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::ceil(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t round(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::round(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t trunc(Catlass::utils::bfloat16_t x)
{
    return Catlass::utils::bfloat16_t(std::trunc(static_cast<float>(x)));
}
inline Catlass::utils::bfloat16_t fmod(Catlass::utils::bfloat16_t x, Catlass::utils::bfloat16_t y)
{
    return Catlass::utils::bfloat16_t(std::fmod(static_cast<float>(x), static_cast<float>(y)));
}
inline bool isnan(Catlass::utils::bfloat16_t x)
{
    return std::isnan(static_cast<float>(x));
}
inline bool isinf(Catlass::utils::bfloat16_t x)
{
    return std::isinf(static_cast<float>(x));
}
inline bool isfinite(Catlass::utils::bfloat16_t x)
{
    return std::isfinite(static_cast<float>(x));
}

// --- hash (for unordered containers) ---
template <>
struct hash<Catlass::utils::bfloat16_t> {
    size_t operator()(Catlass::utils::bfloat16_t v) const noexcept
    {
        return hash<uint16_t>{}(v.bits);
    }
};

// --- limits ---
template <>
struct numeric_limits<Catlass::utils::bfloat16_t> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr int digits = 8;
    static constexpr int digits10 = 2;
    static constexpr int max_digits10 = 4;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr int radix = 2;
    static constexpr int min_exponent = -126;
    static constexpr int min_exponent10 = -37;
    static constexpr int max_exponent = 127;
    static constexpr int max_exponent10 = 38;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr bool has_denorm = true;
    static constexpr bool has_denorm_loss = false;
    static constexpr bool is_iec559 = true;
    static constexpr bool is_bounded = true;
    static constexpr bool is_modulo = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr std::float_round_style round_style = std::round_to_nearest;

    static constexpr Catlass::utils::bfloat16_t min()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x0080);
    } // Smallest normalized positive: 2^-126
    static constexpr Catlass::utils::bfloat16_t lowest()
    {
        return Catlass::utils::bfloat16_t::from_bits(0xFF7F);
    } // -(2-2^-7)*2^127
    static constexpr Catlass::utils::bfloat16_t max()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x7F7F);
    } // (2-2^-7)*2^127

    static constexpr Catlass::utils::bfloat16_t epsilon()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x3B00);
    } // 2^-7

    static constexpr Catlass::utils::bfloat16_t round_error()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x3F00);
    } // 0.5f
    static constexpr Catlass::utils::bfloat16_t infinity()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x7F80);
    }
    static constexpr Catlass::utils::bfloat16_t quiet_NaN()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x7FC0);
    }
    static constexpr Catlass::utils::bfloat16_t signaling_NaN()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x7F40);
    }
    static constexpr Catlass::utils::bfloat16_t denorm_min()
    {
        return Catlass::utils::bfloat16_t::from_bits(0x0001);
    } // Smallest positive subnormal: 2^-133
};
} // namespace std

#endif // CATLASS_BFLOAT16_T_HPP
