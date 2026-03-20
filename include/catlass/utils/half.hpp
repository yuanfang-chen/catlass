/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_UTILS_HALF_HPP
#define CATLASS_UTILS_HALF_HPP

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

/// Host-side IEEE 754 half (1 sign, 5 exponent, 10 mantissa). Layout matches device __half.
/// Header-only, trivially copyable, usable like a native floating type.
struct half {
    uint16_t bits = 0;

    half() = default;
    half(const half &) = default;
    half(half &&) = default;
    half &operator=(const half &) = default;
    half &operator=(half &&) = default;

    explicit half(float f)
    {
        bits = float_to_bits(f);
    }
    explicit half(double d)
        : half(static_cast<float>(d))
    {
    }

    operator float() const
    {
        return bits_to_float(bits);
    }

    // --- Comparison ---
    bool operator<(const half &other) const
    {
        return static_cast<float>(*this) < static_cast<float>(other);
    }
    bool operator>(const half &other) const
    {
        return static_cast<float>(*this) > static_cast<float>(other);
    }
    bool operator<=(const half &other) const
    {
        return static_cast<float>(*this) <= static_cast<float>(other);
    }
    bool operator>=(const half &other) const
    {
        return static_cast<float>(*this) >= static_cast<float>(other);
    }
    bool operator==(const half &other) const
    {
        return bits == other.bits;
    }
    bool operator!=(const half &other) const
    {
        return bits != other.bits;
    }

    // --- Arithmetic ---
    half operator+() const
    {
        return *this;
    }
    half operator-() const
    {
        return half(-static_cast<float>(*this));
    }

    half operator+(const half &other) const
    {
        return half(static_cast<float>(*this) + static_cast<float>(other));
    }
    half operator-(const half &other) const
    {
        return half(static_cast<float>(*this) - static_cast<float>(other));
    }
    half operator*(const half &other) const
    {
        return half(static_cast<float>(*this) * static_cast<float>(other));
    }
    half operator/(const half &other) const
    {
        return half(static_cast<float>(*this) / static_cast<float>(other));
    }

    half &operator+=(const half &other)
    {
        *this = *this + other;
        return *this;
    }
    half &operator-=(const half &other)
    {
        *this = *this - other;
        return *this;
    }
    half &operator*=(const half &other)
    {
        *this = *this * other;
        return *this;
    }
    half &operator/=(const half &other)
    {
        *this = *this / other;
        return *this;
    }

    static constexpr half from_bits(uint16_t b)
    {
        half r;
        r.bits = b;
        return r;
    }

private:
    static uint16_t float_to_bits(float f)
    {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(float));
        uint32_t sign = (u >> 31) & 1;
        int32_t exp = ((u >> 23) & 0xff) - 127;
        uint32_t mant = u & 0x7fffff;

        if (exp >= 16) {
            return static_cast<uint16_t>((sign << 15) | 0x7c00);
        }
        if (exp <= -25) {
            return static_cast<uint16_t>(sign << 15);
        }

        uint32_t half_exp;
        uint32_t half_mant;
        if (exp <= -15) {
            half_exp = 0;
            half_mant = (mant | 0x800000) >> (14 - exp);
        } else {
            half_exp = static_cast<uint32_t>(exp + 15);
            half_mant = mant >> 13;
            if (mant & 0x1000) {
                half_mant++;
                if (half_mant & 0x400) {
                    half_mant = 0;
                    half_exp++;
                }
            }
        }
        return static_cast<uint16_t>((sign << 15) | (half_exp << 10) | (half_mant & 0x3ff));
    }

    static float bits_to_float(uint16_t h)
    {
        uint32_t sign = (h >> 15) & 1;
        uint32_t exp = (h >> 10) & 0x1f;
        uint32_t mant = h & 0x3ff;

        if (exp == 0x1f) {
            uint32_t u = (sign << 31) | 0x7f800000 | (mant ? 0x400000u : 0u);
            float f;
            std::memcpy(&f, &u, sizeof(float));
            return f;
        }
        if (exp == 0) {
            if (mant == 0) {
                uint32_t u = sign << 31;
                float f;
                std::memcpy(&f, &u, sizeof(float));
                return f;
            }
            int n = 0;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                n++;
            }
            mant &= 0x3ff;
            exp = 14 - n;
        }
        uint32_t u = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
        float f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }
};

inline std::ostream &operator<<(std::ostream &os, half v)
{
    return os << static_cast<float>(v);
}
inline std::istream &operator>>(std::istream &is, half &v)
{
    float f;
    if (is >> f)
        v = half(f);
    return is;
}

} // namespace utils
} // namespace Catlass

namespace std {
template <>
struct is_floating_point<Catlass::utils::half> : std::true_type {};

// --- cmath overloads (same set as float) ---
inline Catlass::utils::half abs(Catlass::utils::half x)
{
    return Catlass::utils::half(std::fabs(static_cast<float>(x)));
}
inline Catlass::utils::half fabs(Catlass::utils::half x)
{
    return Catlass::utils::half(std::fabs(static_cast<float>(x)));
}
inline Catlass::utils::half sqrt(Catlass::utils::half x)
{
    return Catlass::utils::half(std::sqrt(static_cast<float>(x)));
}
inline Catlass::utils::half sin(Catlass::utils::half x)
{
    return Catlass::utils::half(std::sin(static_cast<float>(x)));
}
inline Catlass::utils::half cos(Catlass::utils::half x)
{
    return Catlass::utils::half(std::cos(static_cast<float>(x)));
}
inline Catlass::utils::half tan(Catlass::utils::half x)
{
    return Catlass::utils::half(std::tan(static_cast<float>(x)));
}
inline Catlass::utils::half exp(Catlass::utils::half x)
{
    return Catlass::utils::half(std::exp(static_cast<float>(x)));
}
inline Catlass::utils::half log(Catlass::utils::half x)
{
    return Catlass::utils::half(std::log(static_cast<float>(x)));
}
inline Catlass::utils::half log10(Catlass::utils::half x)
{
    return Catlass::utils::half(std::log10(static_cast<float>(x)));
}
inline Catlass::utils::half pow(Catlass::utils::half base, Catlass::utils::half exp)
{
    return Catlass::utils::half(std::pow(static_cast<float>(base), static_cast<float>(exp)));
}
inline Catlass::utils::half floor(Catlass::utils::half x)
{
    return Catlass::utils::half(std::floor(static_cast<float>(x)));
}
inline Catlass::utils::half ceil(Catlass::utils::half x)
{
    return Catlass::utils::half(std::ceil(static_cast<float>(x)));
}
inline Catlass::utils::half round(Catlass::utils::half x)
{
    return Catlass::utils::half(std::round(static_cast<float>(x)));
}
inline Catlass::utils::half trunc(Catlass::utils::half x)
{
    return Catlass::utils::half(std::trunc(static_cast<float>(x)));
}
inline Catlass::utils::half fmod(Catlass::utils::half x, Catlass::utils::half y)
{
    return Catlass::utils::half(std::fmod(static_cast<float>(x), static_cast<float>(y)));
}
inline bool isnan(Catlass::utils::half x)
{
    return std::isnan(static_cast<float>(x));
}
inline bool isinf(Catlass::utils::half x)
{
    return std::isinf(static_cast<float>(x));
}
inline bool isfinite(Catlass::utils::half x)
{
    return std::isfinite(static_cast<float>(x));
}

// --- hash (for unordered containers) ---
template <>
struct hash<Catlass::utils::half> {
    size_t operator()(Catlass::utils::half v) const noexcept
    {
        return hash<uint16_t>{}(v.bits);
    }
};

// --- limits ---
template <>
struct numeric_limits<Catlass::utils::half> {
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr int digits = 11;
    static constexpr int digits10 = 3;
    static constexpr int max_digits10 = 5;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr int radix = 2;
    static constexpr int min_exponent = -13;
    static constexpr int min_exponent10 = -4;
    static constexpr int max_exponent = 16;
    static constexpr int max_exponent10 = 4;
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

    static constexpr Catlass::utils::half min()
    {
        return Catlass::utils::half::from_bits(0x0400);
    } // Smallest normalized positive half: 2^-14 ≈ 6.10352e-05
    static constexpr Catlass::utils::half lowest()
    {
        return Catlass::utils::half::from_bits(0xFBFF);
    } // -65504
    static constexpr Catlass::utils::half max()
    {
        return Catlass::utils::half::from_bits(0x7BFF);
    } // 65504

    static constexpr Catlass::utils::half epsilon()
    {
        return Catlass::utils::half::from_bits(0x1400);
    } // 2^-10 ≈ 0.00097656

    static constexpr Catlass::utils::half round_error()
    {
        return Catlass::utils::half::from_bits(0x3800);
    } // 0.5f
    static constexpr Catlass::utils::half infinity()
    {
        return Catlass::utils::half::from_bits(0x7C00);
    }
    static constexpr Catlass::utils::half quiet_NaN()
    {
        return Catlass::utils::half::from_bits(0x7E00);
    }
    static constexpr Catlass::utils::half signaling_NaN()
    {
        return Catlass::utils::half::from_bits(0x7D00);
    }
    static constexpr Catlass::utils::half denorm_min()
    {
        return Catlass::utils::half::from_bits(0x0001);
    } // Smallest positive subnormal: 2^-24 ≈ 5.96046e-08
};
} // namespace std

#endif // CATLASS_HALF_HPP
