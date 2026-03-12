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
 * any single upstream file). The API and behavior are inspired by
 * Eigen::bfloat16 (BF16). Eigen is licensed under the Mozilla Public License,
 * v. 2.0. If a copy of the MPL was not distributed with this file, you may
 * obtain one at https://mozilla.org/MPL/2.0/.
 *
 * This implementation was written from scratch for use without Eigen; it
 * provides ml_dtypes::bfloat16 (float conversion, operator*, std::numeric_limits,
 * NumTraits<bfloat16>), depends only on numext::bit_cast from dtype_base.h,
 * and does not depend on half.h.
 * ---------------------------------------------------------------------------
 */

#ifndef ML_DTYPES_BFLOAT16_H_
#define ML_DTYPES_BFLOAT16_H_

#include "dtype_base.h"

#include <cstdint>
#include <limits>

namespace ml_dtypes {

struct bfloat16 {
  uint16_t x{0};
  bfloat16() = default;
  explicit bfloat16(float f);
  explicit operator float() const;
  uint16_t rep() const { return x; }
  static bfloat16 FromRep(uint16_t r) { bfloat16 h; h.x = r; return h; }
};

inline bfloat16::bfloat16(float f) {
  uint32_t u = numext::bit_cast<uint32_t>(f);
  x = static_cast<uint16_t>(u >> 16);
}

inline bfloat16::operator float() const {
  uint32_t u = static_cast<uint32_t>(x) << 16;
  return numext::bit_cast<float>(u);
}

inline bfloat16 operator*(bfloat16 a, bfloat16 b) { return bfloat16(static_cast<float>(a) * static_cast<float>(b)); }

template <> struct NumTraits<bfloat16> {
  static constexpr int digits() { return 8; }
  static bfloat16 infinity() { return bfloat16::FromRep(0x7F80u); }
  static bfloat16 quiet_NaN() { return bfloat16::FromRep(0x7FC0u); }
  static bfloat16 highest() { return bfloat16::FromRep(0x7F7Fu); }
};

}  // namespace ml_dtypes

namespace std {
template <> struct numeric_limits<ml_dtypes::bfloat16> {
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr int digits = 8;
  static ml_dtypes::bfloat16 min() { return ml_dtypes::bfloat16::FromRep(0x0080); }
  static ml_dtypes::bfloat16 max() { return ml_dtypes::bfloat16::FromRep(0x7F7F); }
  static ml_dtypes::bfloat16 lowest() { return ml_dtypes::bfloat16::FromRep(0xFF7F); }
  static ml_dtypes::bfloat16 epsilon() { return ml_dtypes::bfloat16::FromRep(0x3C00); }
};
}  // namespace std

#endif  // ML_DTYPES_BFLOAT16_H_
