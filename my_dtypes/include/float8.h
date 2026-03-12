#ifndef MY_DTYPES_FLOAT8_H_
#define MY_DTYPES_FLOAT8_H_

#include <cstdint>
#include <cmath>
#include <limits>
#include <type_traits>

namespace my_dtypes {
namespace float8_internal {

// ============================================================================
// float8 类型基础模板
// ============================================================================

template <typename Derived>
class float8_base {
protected:
  uint8_t rep_;
  
  constexpr float8_base() : rep_(0) {}
  explicit constexpr float8_base(uint8_t rep) : rep_(rep) {}
  
public:
  static constexpr int kBits = 8;
  
  constexpr uint8_t rep() const {
    return rep_;
  }
  
  static constexpr Derived from_rep(uint8_t rep) {
    return Derived(rep);
  }
};

// ============================================================================
// float8_e3m4 (3位指数, 4位尾数)
// 1 sign bit, 3 exponent bits, 4 mantissa bits
// ============================================================================

class float8_e3m4 : public float8_base<float8_e3m4> {
private:
  using Base = float8_base<float8_e3m4>;
  friend class float8_base<float8_e3m4>;
  
  explicit constexpr float8_e3m4(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e3m4() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e3m4(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 3;
    uint8_t mantissa = (f_bits >> 19) & 0x0F;
    
    if (exponent <= 0) {
      rep_ = sign;
    } else if (exponent >= 7) {
      rep_ = sign | 0x70;
    } else {
      rep_ = sign | (exponent << 4) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e3m4(double value) : float8_e3m4(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 4) & 0x7) - 3 + 127;
    uint32_t mantissa = (rep_ & 0x0F) << 19;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
};

// ============================================================================
// float8_e4m3 (4位指数, 3位尾数)
// 1 sign bit, 4 exponent bits, 3 mantissa bits
// ============================================================================

class float8_e4m3 : public float8_base<float8_e4m3> {
private:
  using Base = float8_base<float8_e4m3>;
  friend class float8_base<float8_e4m3>;
  
  explicit constexpr float8_e4m3(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e4m3() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e4m3(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 7;
    uint8_t mantissa = (f_bits >> 20) & 0x07;
    
    if (exponent <= 0) {
      rep_ = sign;
    } else if (exponent >= 15) {
      rep_ = sign | 0x78;
    } else {
      rep_ = sign | (exponent << 3) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e4m3(double value) : float8_e4m3(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 3) & 0x0F) - 7 + 127;
    uint32_t mantissa = (rep_ & 0x07) << 20;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
};

// ============================================================================
// float8_e4m3fn (4位指数, 3位尾数, 无无穷大)
// 1 sign bit, 4 exponent bits, 3 mantissa bits
// ============================================================================

class float8_e4m3fn : public float8_base<float8_e4m3fn> {
private:
  using Base = float8_base<float8_e4m3fn>;
  friend class float8_base<float8_e4m3fn>;
  
  explicit constexpr float8_e4m3fn(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e4m3fn() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e4m3fn(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 7;
    uint8_t mantissa = (f_bits >> 20) & 0x07;
    
    if (exponent <= 0) {
      rep_ = sign;
    } else if (exponent >= 16) {
      rep_ = sign | 0x7F;
    } else {
      rep_ = sign | (exponent << 3) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e4m3fn(double value) : float8_e4m3fn(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 3) & 0x0F) - 7 + 127;
    uint32_t mantissa = (rep_ & 0x07) << 20;
    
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
};

// ============================================================================
// float8_e4m3fnuz (4位指数, 3位尾数, 无无穷大, 无符号零)
// 1 sign bit, 4 exponent bits, 3 mantissa bits
// ============================================================================

class float8_e4m3fnuz : public float8_base<float8_e4m3fnuz> {
private:
  using Base = float8_base<float8_e4m3fnuz>;
  friend class float8_base<float8_e4m3fnuz>;
  
  explicit constexpr float8_e4m3fnuz(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e4m3fnuz() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e4m3fnuz(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 8;
    uint8_t mantissa = (f_bits >> 20) & 0x07;
    
    if (exponent <= 0) {
      rep_ = sign | 0x00;
    } else if (exponent >= 16) {
      rep_ = sign | 0x7F;
    } else {
      rep_ = sign | (exponent << 3) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e4m3fnuz(double value) : float8_e4m3fnuz(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 3) & 0x0F) - 8 + 127;
    uint32_t mantissa = (rep_ & 0x07) << 20;
    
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
};

// ============================================================================
// float8_e4m3b11fnuz (4位指数, 3位尾数, 偏置11)
// 1 sign bit, 4 exponent bits, 3 mantissa bits
// ============================================================================

class float8_e4m3b11fnuz : public float8_base<float8_e4m3b11fnuz> {
private:
  using Base = float8_base<float8_e4m3b11fnuz>;
  friend class float8_base<float8_e4m3b11fnuz>;
  
  explicit constexpr float8_e4m3b11fnuz(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e4m3b11fnuz() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e4m3b11fnuz(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 11;
    uint8_t mantissa = (f_bits >> 20) & 0x07;
    
    if (exponent <= 0) {
      rep_ = sign | 0x00;
    } else if (exponent >= 16) {
      rep_ = sign | 0x7F;
    } else {
      rep_ = sign | (exponent << 3) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e4m3b11fnuz(double value) : float8_e4m3b11fnuz(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 3) & 0x0F) - 11 + 127;
    uint32_t mantissa = (rep_ & 0x07) << 20;
    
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
};

// ============================================================================
// float8_e5m2 (5位指数, 2位尾数)
// 1 sign bit, 5 exponent bits, 2 mantissa bits
// ============================================================================

class float8_e5m2 : public float8_base<float8_e5m2> {
private:
  using Base = float8_base<float8_e5m2>;
  friend class float8_base<float8_e5m2>;
  
  explicit constexpr float8_e5m2(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e5m2() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e5m2(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 15;
    uint8_t mantissa = (f_bits >> 21) & 0x03;
    
    if (exponent <= 0) {
      rep_ = sign;
    } else if (exponent >= 31) {
      rep_ = sign | 0x7C;
    } else {
      rep_ = sign | (exponent << 2) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e5m2(double value) : float8_e5m2(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 2) & 0x1F) - 15 + 127;
    uint32_t mantissa = (rep_ & 0x03) << 21;
    
    if (exponent <= 0) {
      return sign ? -0.0f : 0.0f;
    } else if (exponent >= 255) {
      return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    } else {
      uint32_t f_bits = (sign << 31) | (exponent << 23) | mantissa;
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
};

// ============================================================================
// float8_e5m2fnuz (5位指数, 2位尾数, 无无穷大, 无符号零)
// 1 sign bit, 5 exponent bits, 2 mantissa bits
// ============================================================================

class float8_e5m2fnuz : public float8_base<float8_e5m2fnuz> {
private:
  using Base = float8_base<float8_e5m2fnuz>;
  friend class float8_base<float8_e5m2fnuz>;
  
  explicit constexpr float8_e5m2fnuz(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e5m2fnuz() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e5m2fnuz(float value) : Base() {
    uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
    uint8_t sign = (f_bits >> 24) & 0x80;
    int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 16;
    uint8_t mantissa = (f_bits >> 21) & 0x03;
    
    if (exponent <= 0) {
      rep_ = sign | 0x00;
    } else if (exponent >= 32) {
      rep_ = sign | 0x7F;
    } else {
      rep_ = sign | (exponent << 2) | mantissa;
    }
  }
  
  // 从double转换
  explicit constexpr float8_e5m2fnuz(double value) : float8_e5m2fnuz(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    uint8_t sign = (rep_ >> 7) & 0x1;
    int32_t exponent = ((rep_ >> 2) & 0x1F) - 16 + 127;
    uint32_t mantissa = (rep_ & 0x03) << 21;
    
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
};

// ============================================================================
// float8_e8m0fnu (8位指数, 0位尾数, 无符号)
// 0 sign bit, 8 exponent bits, 0 mantissa bits
// ============================================================================

class float8_e8m0fnu : public float8_base<float8_e8m0fnu> {
private:
  using Base = float8_base<float8_e8m0fnu>;
  friend class float8_base<float8_e8m0fnu>;
  
  explicit constexpr float8_e8m0fnu(uint8_t rep) : Base(rep) {}
  
public:
  constexpr float8_e8m0fnu() : Base() {}
  
  // 从float转换
  explicit constexpr float8_e8m0fnu(float value) : Base() {
    if (value <= 0.0f) {
      rep_ = 0x00;
    } else if (value >= std::numeric_limits<float>::max()) {
      rep_ = 0xFE;
    } else {
      uint32_t f_bits = *reinterpret_cast<uint32_t*>(&value);
      int32_t exponent = ((f_bits >> 23) & 0xFF) - 127 + 127;
      rep_ = static_cast<uint8_t>(exponent);
    }
  }
  
  // 从double转换
  explicit constexpr float8_e8m0fnu(double value) : float8_e8m0fnu(static_cast<float>(value)) {}
  
  // 转换为float
  explicit constexpr operator float() const {
    if (rep_ == 0x00) {
      return 0.0f;
    } else if (rep_ == 0xFF) {
      return std::numeric_limits<float>::quiet_NaN();
    } else {
      int32_t exponent = rep_ - 127 + 127;
      uint32_t f_bits = (exponent << 23);
      return *reinterpret_cast<float*>(&f_bits);
    }
  }
  
  // 转换为double
  explicit constexpr operator double() const {
    return static_cast<double>(static_cast<float>(*this));
  }
};

}  // namespace float8_internal

// 使用float8_internal中的类型
using float8_e3m4 = float8_internal::float8_e3m4;
using float8_e4m3 = float8_internal::float8_e4m3;
using float8_e4m3fn = float8_internal::float8_e4m3fn;
using float8_e4m3fnuz = float8_internal::float8_e4m3fnuz;
using float8_e4m3b11fnuz = float8_internal::float8_e4m3b11fnuz;
using float8_e5m2 = float8_internal::float8_e5m2;
using float8_e5m2fnuz = float8_internal::float8_e5m2fnuz;
using float8_e8m0fnu = float8_internal::float8_e8m0fnu;

// 算术运算符
inline float8_e3m4 operator+(float8_e3m4 a, float8_e3m4 b) {
  return float8_e3m4(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e3m4 operator-(float8_e3m4 a, float8_e3m4 b) {
  return float8_e3m4(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e3m4 operator*(float8_e3m4 a, float8_e3m4 b) {
  return float8_e3m4(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e3m4 operator/(float8_e3m4 a, float8_e3m4 b) {
  return float8_e3m4(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e4m3 operator+(float8_e4m3 a, float8_e4m3 b) {
  return float8_e4m3(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e4m3 operator-(float8_e4m3 a, float8_e4m3 b) {
  return float8_e4m3(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e4m3 operator*(float8_e4m3 a, float8_e4m3 b) {
  return float8_e4m3(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e4m3 operator/(float8_e4m3 a, float8_e4m3 b) {
  return float8_e4m3(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e4m3fn operator+(float8_e4m3fn a, float8_e4m3fn b) {
  return float8_e4m3fn(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e4m3fn operator-(float8_e4m3fn a, float8_e4m3fn b) {
  return float8_e4m3fn(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e4m3fn operator*(float8_e4m3fn a, float8_e4m3fn b) {
  return float8_e4m3fn(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e4m3fn operator/(float8_e4m3fn a, float8_e4m3fn b) {
  return float8_e4m3fn(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e4m3fnuz operator+(float8_e4m3fnuz a, float8_e4m3fnuz b) {
  return float8_e4m3fnuz(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e4m3fnuz operator-(float8_e4m3fnuz a, float8_e4m3fnuz b) {
  return float8_e4m3fnuz(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e4m3fnuz operator*(float8_e4m3fnuz a, float8_e4m3fnuz b) {
  return float8_e4m3fnuz(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e4m3fnuz operator/(float8_e4m3fnuz a, float8_e4m3fnuz b) {
  return float8_e4m3fnuz(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e4m3b11fnuz operator+(float8_e4m3b11fnuz a, float8_e4m3b11fnuz b) {
  return float8_e4m3b11fnuz(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e4m3b11fnuz operator-(float8_e4m3b11fnuz a, float8_e4m3b11fnuz b) {
  return float8_e4m3b11fnuz(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e4m3b11fnuz operator*(float8_e4m3b11fnuz a, float8_e4m3b11fnuz b) {
  return float8_e4m3b11fnuz(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e4m3b11fnuz operator/(float8_e4m3b11fnuz a, float8_e4m3b11fnuz b) {
  return float8_e4m3b11fnuz(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e5m2 operator+(float8_e5m2 a, float8_e5m2 b) {
  return float8_e5m2(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e5m2 operator-(float8_e5m2 a, float8_e5m2 b) {
  return float8_e5m2(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e5m2 operator*(float8_e5m2 a, float8_e5m2 b) {
  return float8_e5m2(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e5m2 operator/(float8_e5m2 a, float8_e5m2 b) {
  return float8_e5m2(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e5m2fnuz operator+(float8_e5m2fnuz a, float8_e5m2fnuz b) {
  return float8_e5m2fnuz(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e5m2fnuz operator-(float8_e5m2fnuz a, float8_e5m2fnuz b) {
  return float8_e5m2fnuz(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e5m2fnuz operator*(float8_e5m2fnuz a, float8_e5m2fnuz b) {
  return float8_e5m2fnuz(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e5m2fnuz operator/(float8_e5m2fnuz a, float8_e5m2fnuz b) {
  return float8_e5m2fnuz(static_cast<float>(a) / static_cast<float>(b));
}

inline float8_e8m0fnu operator+(float8_e8m0fnu a, float8_e8m0fnu b) {
  return float8_e8m0fnu(static_cast<float>(a) + static_cast<float>(b));
}

inline float8_e8m0fnu operator-(float8_e8m0fnu a, float8_e8m0fnu b) {
  return float8_e8m0fnu(static_cast<float>(a) - static_cast<float>(b));
}

inline float8_e8m0fnu operator*(float8_e8m0fnu a, float8_e8m0fnu b) {
  return float8_e8m0fnu(static_cast<float>(a) * static_cast<float>(b));
}

inline float8_e8m0fnu operator/(float8_e8m0fnu a, float8_e8m0fnu b) {
  return float8_e8m0fnu(static_cast<float>(a) / static_cast<float>(b));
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

// float8_e3m4的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e3m4> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 5;
  static constexpr int digits10 = 1;
  static constexpr int max_digits10 = 2;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float8_internal::float8_e3m4 min() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 max() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x6F); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 lowest() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0xEF); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 epsilon() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 round_error() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x20); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 infinity() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x70); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 quiet_NaN() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 signaling_NaN() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x78); }
  static constexpr my_dtypes::float8_internal::float8_e3m4 denorm_min() { return my_dtypes::float8_internal::float8_e3m4::from_rep(0x01); }
};

// float8_e4m3的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e4m3> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 4;
  static constexpr int digits10 = 1;
  static constexpr int max_digits10 = 2;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float8_internal::float8_e4m3 min() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 max() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x77); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 lowest() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0xF7); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 epsilon() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 round_error() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 infinity() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x78); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 quiet_NaN() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 signaling_NaN() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x79); }
  static constexpr my_dtypes::float8_internal::float8_e4m3 denorm_min() { return my_dtypes::float8_internal::float8_e4m3::from_rep(0x01); }
};

// float8_e4m3fn的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e4m3fn> {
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
  
  static constexpr my_dtypes::float8_internal::float8_e4m3fn min() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn max() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x7E); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn lowest() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0xFE); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn epsilon() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn round_error() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn infinity() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn quiet_NaN() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn signaling_NaN() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fn denorm_min() { return my_dtypes::float8_internal::float8_e4m3fn::from_rep(0x01); }
};

// float8_e4m3fnuz的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e4m3fnuz> {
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
  
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz min() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz max() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz lowest() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz epsilon() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz round_error() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz infinity() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz quiet_NaN() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz signaling_NaN() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3fnuz denorm_min() { return my_dtypes::float8_internal::float8_e4m3fnuz::from_rep(0x01); }
};

// float8_e4m3b11fnuz的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e4m3b11fnuz> {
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
  
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz min() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz max() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz lowest() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz epsilon() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz round_error() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x10); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz infinity() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz quiet_NaN() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz signaling_NaN() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e4m3b11fnuz denorm_min() { return my_dtypes::float8_internal::float8_e4m3b11fnuz::from_rep(0x01); }
};

// float8_e5m2的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e5m2> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 3;
  static constexpr int digits10 = 0;
  static constexpr int max_digits10 = 1;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr float_denorm_style has_denorm = denorm_absent;
  static constexpr bool has_denorm_loss = false;
  static constexpr float_round_style round_style = round_to_nearest;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr bool traps = false;
  static constexpr bool tinyness_before = false;
  
  static constexpr my_dtypes::float8_internal::float8_e5m2 min() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x04); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 max() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x7B); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 lowest() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0xFB); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 epsilon() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x04); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 round_error() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 infinity() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x7C); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 quiet_NaN() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 signaling_NaN() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x7D); }
  static constexpr my_dtypes::float8_internal::float8_e5m2 denorm_min() { return my_dtypes::float8_internal::float8_e5m2::from_rep(0x01); }
};

// float8_e5m2fnuz的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e5m2fnuz> {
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
  
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz min() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x04); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz max() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz lowest() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz epsilon() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x04); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz round_error() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x08); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz infinity() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz quiet_NaN() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz signaling_NaN() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x7F); }
  static constexpr my_dtypes::float8_internal::float8_e5m2fnuz denorm_min() { return my_dtypes::float8_internal::float8_e5m2fnuz::from_rep(0x01); }
};

// float8_e8m0fnu的numeric_limits特化
template <>
class numeric_limits<my_dtypes::float8_internal::float8_e8m0fnu> {
public:
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = false;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr int radix = 2;
  static constexpr int digits = 1;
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
  
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu min() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0x00); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu max() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0xFE); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu lowest() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0x00); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu epsilon() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0x01); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu round_error() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0x01); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu infinity() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu quiet_NaN() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu signaling_NaN() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0xFF); }
  static constexpr my_dtypes::float8_internal::float8_e8m0fnu denorm_min() { return my_dtypes::float8_internal::float8_e8m0fnu::from_rep(0x00); }
};

}  // namespace std

#endif  // MY_DTYPES_FLOAT8_H_
