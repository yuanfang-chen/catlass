#ifndef MY_DTYPES_MXFLOAT_H_
#define MY_DTYPES_MXFLOAT_H_

#include <cstdint>
#include <cmath>
#include <limits>
#include <type_traits>

namespace my_dtypes {

// ============================================================================
// float6_e2m3fn (2位指数, 3位尾数)
// 1 sign bit, 2 exponent bits, 3 mantissa bits
// ============================================================================

class float6_e2m3fn {
private:
  uint8_t bits_;
  
  explicit constexpr float6_e2m3fn(uint8_t bits) : bits_(bits) {}
  
public:
  constexpr float6_e2m3fn() : bits_(0) {}
  
  // 从float转换
  explicit constexpr float6_e2m3fn(float value) : bits_(0) {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 26) & 0x20;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 2;
    uint8_t mantissa = (f_bits >> 20) & 0x07;
    
    if (exponent <= 0) {
      bits_ = sign;
    } else if (exponent >= 4) {
      bits_ = sign | 0x3F;
    } else {
      bits_ = sign | (exponent << 3) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float6_e2m3fn(double value) : float6_e2m3fn(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (bits_ >> 5) & 0x1;
    int32_t exponent = ((bits_ >> 3) & 0x3) - 2 + 127;
    uint32_t mantissa = (bits_ & 0x07) << 20;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
  
  constexpr uint8_t bits() const {
    return bits_;
  }
  
  static constexpr float6_e2m3fn from_bits(uint8_t bits) {
    return float6_e2m3fn(bits);
  }
};

// ============================================================================
// float6_e3m2fn (3位指数, 2位尾数)
// 1 sign bit, 3 exponent bits, 2 mantissa bits
// ============================================================================

class float6_e3m2fn {
private:
  uint8_t bits_;
  
  explicit constexpr float6_e3m2fn(uint8_t bits) : bits_(bits) {}
  
public:
  constexpr float6_e3m2fn() : bits_(0) {}
  
  // 从float转换
  explicit constexpr float6_e3m2fn(float value) : bits_(0) {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 26) & 0x20;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 3;
    uint8_t mantissa = (f_bits >> 21) & 0x03;
    
    if (exponent <= 0) {
      bits_ = sign;
    } else if (exponent >= 8) {
      bits_ = sign | 0x3F;
    } else {
      bits_ = sign | (exponent << 2) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float6_e3m2fn(double value) : float6_e3m2fn(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (bits_ >> 5) & 0x1;
    int32_t exponent = ((bits_ >> 2) & 0x7) - 3 + 127;
    uint32_t mantissa = (bits_ & 0x03) << 21;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
  
  constexpr uint8_t bits() const {
    return bits_;
  }
  
  static constexpr float6_e3m2fn from_bits(uint8_t bits) {
    return float6_e3m2fn(bits);
  }
};

// ============================================================================
// float4_e2m1fn (2位指数, 1位尾数)
// 1 sign bit, 2 exponent bits, 1 mantissa bit
// ============================================================================

class float4_e2m1fn {
private:
  uint8_t bits_;
  
  explicit constexpr float4_e2m1fn(uint8_t bits) : bits_(bits) {}
  
public:
  constexpr float4_e2m1fn() : bits_(0) {}
  
  // 从float转换
  explicit constexpr float4_e2m1fn(float value) : bits_(0) {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 28) & 0x08;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 2;
    uint8_t mantissa = (f_bits >> 22) & 0x01;
    
    if (exponent <= 0) {
      bits_ = sign;
    } else if (exponent >= 4) {
      bits_ = sign | 0x0F;
    } else {
      bits_ = sign | (exponent << 1) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float4_e2m1fn(double value) : float4_e2m1fn(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (bits_ >> 3) & 0x1;
    int32_t exponent = ((bits_ >> 1) & 0x3) - 2 + 127;
    uint32_t mantissa = (bits_ & 0x01) << 22;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
  
  constexpr uint8_t bits() const {
    return bits_;
  }
  
  static constexpr float4_e2m1fn from_bits(uint8_t bits) {
    return float4_e2m1fn(bits);
  }
};

// ============================================================================
// 运算符重载
// ============================================================================

// float6_e2m3fn 运算符
inline float6_e2m3fn operator+(float6_e2m3fn a, float6_e2m3fn b) {
  return float6_e2m3fn(static_cast<float>(a) + static_cast<float>(b));
}

inline float6_e2m3fn operator-(float6_e2m3fn a, float6_e2m3fn b) {
  return float6_e2m3fn(static_cast<float>(a) - static_cast<float>(b));
}

inline float6_e2m3fn operator*(float6_e2m3fn a, float6_e2m3fn b) {
  return float6_e2m3fn(static_cast<float>(a) * static_cast<float>(b));
}

inline float6_e2m3fn operator/(float6_e2m3fn a, float6_e2m3fn b) {
  return float6_e2m3fn(static_cast<float>(a) / static_cast<float>(b));
}

// float6_e3m2fn 运算符
inline float6_e3m2fn operator+(float6_e3m2fn a, float6_e3m2fn b) {
  return float6_e3m2fn(static_cast<float>(a) + static_cast<float>(b));
}

inline float6_e3m2fn operator-(float6_e3m2fn a, float6_e3m2fn b) {
  return float6_e3m2fn(static_cast<float>(a) - static_cast<float>(b));
}

inline float6_e3m2fn operator*(float6_e3m2fn a, float6_e3m2fn b) {
  return float6_e3m2fn(static_cast<float>(a) * static_cast<float>(b));
}

inline float6_e3m2fn operator/(float6_e3m2fn a, float6_e3m2fn b) {
  return float6_e3m2fn(static_cast<float>(a) / static_cast<float>(b));
}

// float4_e2m1fn 运算符
inline float4_e2m1fn operator+(float4_e2m1fn a, float4_e2m1fn b) {
  return float4_e2m1fn(static_cast<float>(a) + static_cast<float>(b));
}

inline float4_e2m1fn operator-(float4_e2m1fn a, float4_e2m1fn b) {
  return float4_e2m1fn(static_cast<float>(a) - static_cast<float>(b));
}

inline float4_e2m1fn operator*(float4_e2m1fn a, float4_e2m1fn b) {
  return float4_e2m1fn(static_cast<float>(a) * static_cast<float>(b));
}

inline float4_e2m1fn operator/(float4_e2m1fn a, float4_e2m1fn b) {
  return float4_e2m1fn(static_cast<float>(a) / static_cast<float>(b));
}

// 比较运算符
template <typename T>
inline bool operator==(T a, T b) {
  return static_cast<float>(a) == static_cast<float>(b);
}

template <typename T>
inline bool operator!=(T a, T b) {
  return static_cast<float>(a) != static_cast<float>(b);
}

template <typename T>
inline bool operator<(T a, T b) {
  return static_cast<float>(a) < static_cast<float>(b);
}

template <typename T>
inline bool operator<=(T a, T b) {
  return static_cast<float>(a) <= static_cast<float>(b);
}

template <typename T>
inline bool operator>(T a, T b) {
  return static_cast<float>(a) > static_cast<float>(b);
}

template <typename T>
inline bool operator>=(T a, T b) {
  return static_cast<float>(a) >= static_cast<float>(b);
}

}  // namespace my_dtypes

// 特化std::numeric_limits
namespace std {

// float6_e2m3fn的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float6_e2m3fn> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 4;
  static constexpr int digits10 = 1;
  static constexpr int max_digits10 = 2;
  static constexpr bool has_infinity = false;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = false;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float6_e2m3fn min() { return my_dtypes::float6_e2m3fn::from_bits(0x10); }
  static constexpr my_dtypes::float6_e2m3fn max() { return my_dtypes::float6_e2m3fn::from_bits(0x3E); }
  static constexpr my_dtypes::float6_e2m3fn lowest() { return my_dtypes::float6_e2m3fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e2m3fn epsilon() { return my_dtypes::float6_e2m3fn::from_bits(0x10); }
  static constexpr my_dtypes::float6_e2m3fn round_error() { return my_dtypes::float6_e2m3fn::from_bits(0x18); }
  static constexpr my_dtypes::float6_e2m3fn infinity() { return my_dtypes::float6_e2m3fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e2m3fn quiet_NaN() { return my_dtypes::float6_e2m3fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e2m3fn signaling_NaN() { return my_dtypes::float6_e2m3fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e2m3fn denorm_min() { return my_dtypes::float6_e2m3fn::from_bits(0x01); }
};

// float6_e3m2fn的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float6_e3m2fn> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 3;
  static constexpr int digits10 = 0;
  static constexpr int max_digits10 = 1;
  static constexpr bool has_infinity = false;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = false;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float6_e3m2fn min() { return my_dtypes::float6_e3m2fn::from_bits(0x04); }
  static constexpr my_dtypes::float6_e3m2fn max() { return my_dtypes::float6_e3m2fn::from_bits(0x3E); }
  static constexpr my_dtypes::float6_e3m2fn lowest() { return my_dtypes::float6_e3m2fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e3m2fn epsilon() { return my_dtypes::float6_e3m2fn::from_bits(0x04); }
  static constexpr my_dtypes::float6_e3m2fn round_error() { return my_dtypes::float6_e3m2fn::from_bits(0x08); }
  static constexpr my_dtypes::float6_e3m2fn infinity() { return my_dtypes::float6_e3m2fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e3m2fn quiet_NaN() { return my_dtypes::float6_e3m2fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e3m2fn signaling_NaN() { return my_dtypes::float6_e3m2fn::from_bits(0x3F); }
  static constexpr my_dtypes::float6_e3m2fn denorm_min() { return my_dtypes::float6_e3m2fn::from_bits(0x01); }
};

// float4_e2m1fn的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float4_e2m1fn> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 2;
  static constexpr int digits10 = 0;
  static constexpr int max_digits10 = 1;
  static constexpr bool has_infinity = false;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = false;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float4_e2m1fn min() { return my_dtypes::float4_e2m1fn::from_bits(0x04); }
  static constexpr my_dtypes::float4_e2m1fn max() { return my_dtypes::float4_e2m1fn::from_bits(0x0E); }
  static constexpr my_dtypes::float4_e2m1fn lowest() { return my_dtypes::float4_e2m1fn::from_bits(0x0F); }
  static constexpr my_dtypes::float4_e2m1fn epsilon() { return my_dtypes::float4_e2m1fn::from_bits(0x04); }
  static constexpr my_dtypes::float4_e2m1fn round_error() { return my_dtypes::float4_e2m1fn::from_bits(0x06); }
  static constexpr my_dtypes::float4_e2m1fn infinity() { return my_dtypes::float4_e2m1fn::from_bits(0x0F); }
  static constexpr my_dtypes::float4_e2m1fn quiet_NaN() { return my_dtypes::float4_e2m1fn::from_bits(0x0F); }
  static constexpr my_dtypes::float4_e2m1fn signaling_NaN() { return my_dtypes::float4_e2m1fn::from_bits(0x0F); }
  static constexpr my_dtypes::float4_e2m1fn denorm_min() { return my_dtypes::float4_e2m1fn::from_bits(0x01); }
};

}  // namespace std

#endif  // MY_DTYPES_MXFLOAT_H_
