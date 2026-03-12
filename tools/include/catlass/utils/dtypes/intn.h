#include <cstdint>
namespace Catlass::utils::dtypes {
    template <unsigned N, typename UnderlyingTy>
    struct intn{
        using SignedUnderlyingTy = std::make_signed_t<UnderlyingTy>;
        using UnsignedUnderlyingTy = std::make_unsigned_t<UnderlyingTy>;
        static constexpr int kUnderlyingBits =
            std::numeric_limits<UnsignedUnderlyingTy>::digits;

        static_assert(
            std::is_same_v<UnderlyingTy, uint8_t> ||
            std::is_same_v<UnderlyingTy, int8_t>,
            "The underyling type must be a signed or unsigned 8-bit integer.");
        static inline constexpr UnderlyingTy Mask(UnderlyingTy v) {
            return static_cast<UnsignedUnderlyingTy>(
                static_cast<UnsignedUnderlyingTy>(v) << (kUnderlyingBits - N)) >>
            (kUnderlyingBits - N);
        }
        static inline constexpr UnderlyingTy ExtendToFullWidth(UnderlyingTy v) {
            return static_cast<UnderlyingTy>(static_cast<UnderlyingTy>(v)
                << (kUnderlyingBits - N)) >>
            (kUnderlyingBits - N);
        }
        inline constexpr UnderlyingTy IntValue() const {
            return ExtendToFullWidth(v_);
        }
        public:
        constexpr intn() noexcept : v_(0) {}
        constexpr intn(const intn& other) noexcept = default;
        constexpr intn(intn&& other) noexcept = default;
        constexpr intn& operator=(const intn& other) = default;
        constexpr intn& operator=(intn&&) = default;
        explicit constexpr intn(UnderlyingTy val) : v_(Mask(val)) {}
        template <typename T>
        explicit constexpr intn(T t) : intn(static_cast<UnderlyingTy>(t)) {}
        static constexpr intn highest() { return intn((1 << digits) - 1); }
        static constexpr intn lowest() {
            return std::is_signed_v<UnderlyingTy> ? intn(1) << digits : intn(0);
        }
        template <typename T>
        explicit constexpr operator T() const {
            return static_cast<T>(IntValue());
        }
        // NOLINTNEXTLINE(google-explicit-constructor)
        constexpr operator std::optional<int64_t>() const {
            return static_cast<int64_t>(IntValue());
        }
        constexpr intn operator-() const { return intn(-v_); }
        constexpr intn operator+(const intn& other) const {
            return intn(v_ + other.v_);
        }
        constexpr intn operator-(const intn& other) const {
            return intn(v_ - other.v_);
        }
        };
}