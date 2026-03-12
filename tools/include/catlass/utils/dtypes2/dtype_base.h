/*
 * ---------------------------------------------------------------------------
 * [RESERVED] Your license and copyright for this distribution
 * ---------------------------------------------------------------------------
 * (Insert your license and copyright here.)
 *
 * ---------------------------------------------------------------------------
 * File origin and third-party references
 * ---------------------------------------------------------------------------
 * This file is an original, standalone implementation (not a direct copy of
 * any single upstream file). The design and functionality are inspired by:
 *
 *   - Eigen (numext::bit_cast, isnan, isinf, abs, get_integer_by_size;
 *     NumTraits). Eigen is licensed under the Mozilla Public License, v. 2.0.
 *     If a copy of the MPL was not distributed with this file, you may obtain
 *     one at https://mozilla.org/MPL/2.0/.
 *
 *   - Use of the above facilities in jax-ml/ml_dtypes (Apache License 2.0,
 *     http://www.apache.org/licenses/LICENSE-2.0).
 *
 * This implementation was written from scratch for use without Eigen; it
 * provides numext and NumTraits(float/double) only. half and bfloat16 are
 * defined in half.h and bfloat16.h respectively.
 * ---------------------------------------------------------------------------
 */

#ifndef ML_DTYPES_DTYPE_BASE_H_
#define ML_DTYPES_DTYPE_BASE_H_

#include <cstdint>
#include <limits>
#include <type_traits>
#include <cmath>

#if (defined(__cpp_lib_bitops) && __cpp_lib_bitops >= 201907L)
#include <bit>
#endif

namespace ml_dtypes {

namespace numext {

#if (defined(__cpp_lib_bitops) && __cpp_lib_bitops >= 201907L)
template <typename To, typename From>
inline To bit_cast(const From& from) noexcept {
  return std::bit_cast<To>(from);
}
#else
template <typename To, typename From>
inline To bit_cast(const From& from) noexcept {
  static_assert(sizeof(To) == sizeof(From) && std::is_trivially_copyable_v<From> && std::is_trivially_copyable_v<To>, "");
  To to;
  __builtin_memcpy(&to, &from, sizeof(To));
  return to;
}
#endif

template <typename T>
inline bool isnan(T x) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return std::isnan(x);
  } else {
    return std::isnan(static_cast<float>(x));
  }
}

template <typename T>
inline bool isinf(T x) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return std::isinf(x);
  } else {
    return std::isinf(static_cast<float>(x));
  }
}

template <typename T>
inline T abs(T x) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return std::fabs(x);
  } else {
    return static_cast<T>(std::fabs(static_cast<float>(x)));
  }
}

template <int kNumBytes>
struct get_integer_by_size;
template <> struct get_integer_by_size<1> { using unsigned_type = uint8_t;  using signed_type = int8_t; };
template <> struct get_integer_by_size<2> { using unsigned_type = uint16_t; using signed_type = int16_t; };
template <> struct get_integer_by_size<4> { using unsigned_type = uint32_t; using signed_type = int32_t; };
template <> struct get_integer_by_size<8> { using unsigned_type = uint64_t; using signed_type = int64_t; };

}  // namespace numext

template <typename T>
struct NumTraits;

template <> struct NumTraits<float> {
  static constexpr int digits() { return std::numeric_limits<float>::digits; }
  static constexpr float infinity() { return std::numeric_limits<float>::infinity(); }
  static constexpr float quiet_NaN() { return std::numeric_limits<float>::quiet_NaN(); }
  static constexpr float highest() { return std::numeric_limits<float>::max(); }
};

template <> struct NumTraits<double> {
  static constexpr int digits() { return std::numeric_limits<double>::digits; }
  static constexpr double infinity() { return std::numeric_limits<double>::infinity(); }
  static constexpr double quiet_NaN() { return std::numeric_limits<double>::quiet_NaN(); }
  static constexpr double highest() { return std::numeric_limits<double>::max(); }
};

}  // namespace ml_dtypes

#endif  // ML_DTYPES_DTYPE_BASE_H_
