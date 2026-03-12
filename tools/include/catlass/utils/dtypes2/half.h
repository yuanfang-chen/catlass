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
 * any single upstream file). The API and behavior are inspired by Eigen::half
 * (FP16). Eigen is licensed under the Mozilla Public License, v. 2.0. If a
 * copy of the MPL was not distributed with this file, you may obtain one at
 * https://mozilla.org/MPL/2.0/.
 *
 * This implementation was written from scratch for use without Eigen; it
 * provides ml_dtypes::half (float conversion, operator*, std::numeric_limits,
 * NumTraits<half>), and depends only on numext::bit_cast from dtype_base.h.
 * ---------------------------------------------------------------------------
 */

#ifndef ML_DTYPES_HALF_H_
#define ML_DTYPES_HALF_H_

#include "dtype_base.h"

#include <cstdint>
#include <limits>

namespace ml_dtypes {

struct half {
  uint16_t x{0};
  half() = default;
  explicit half(float f);
  explicit operator float() const;
  uint16_t rep() const { return x; }
  static half FromRep(uint16_t r) { half h; h.x = r; return h; }
};

inline half::half(float f) {
  uint32_t u = numext::bit_cast<uint32_t>(f);
  uint32_t sign = u & 0x80000000u;
  int exp = static_cast<int>((u >> 23) & 0xFF) - 127;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp >= 16) { x = static_cast<uint16_t>((sign >> 16) | 0x7C00u); return; }
  if (exp <= -15) { x = static_cast<uint16_t>(sign >> 16); return; }
  x = static_cast<uint16_t>((sign >> 16) | ((exp + 15) << 10) | (mant >> 13));
}

inline half::operator float() const {
  uint32_t sign = static_cast<uint32_t>(x & 0x8000u) << 16;
  int exp = (x >> 10) & 0x1F;
  uint32_t mant = static_cast<uint32_t>(x & 0x3FFu) << 13;
  if (exp == 0x1F) return numext::bit_cast<float>(sign | 0x7F800000u | (mant ? 0x400000u : 0u));
  if (exp == 0) return numext::bit_cast<float>(sign | mant);
  return numext::bit_cast<float>(sign | (static_cast<uint32_t>(exp + 127 - 15) << 23) | mant);
}

inline half operator*(half a, half b) { return half(static_cast<float>(a) * static_cast<float>(b)); }

template <> struct NumTraits<half> {
  static constexpr int digits() { return 11; }
  static half infinity() { return half::FromRep(0x7C00u); }
  static half quiet_NaN() { return half::FromRep(0x7E00u); }
  static half highest() { return half::FromRep(0x7BFFu); }
};

}  // namespace ml_dtypes

namespace std {
template <> struct numeric_limits<ml_dtypes::half> {
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr int digits = 11;
  static ml_dtypes::half min() { return ml_dtypes::half::FromRep(0x0400); }
  static ml_dtypes::half max() { return ml_dtypes::half::FromRep(0x7BFF); }
  static ml_dtypes::half lowest() { return ml_dtypes::half::FromRep(0xFBFF); }
  static ml_dtypes::half epsilon() { return ml_dtypes::half::FromRep(0x1400); }
};
}  // namespace std

#endif  // ML_DTYPES_HALF_H_
