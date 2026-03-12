#include <cstdint>

#include "intn.h"
namespace Catlass::utils::dtypes {
// intn
using int1 = intn<1, int8_t>;
using int2 = intn<2, int8_t>;
using uint1 = intn<1, uint8_t>;
using uint2 = intn<2, uint8_t>;
using int4 = intn<4, int8_t>;
using uint4 = intn<4, uint8_t>;
} // namespace Catlass::utils::dtypes