#include "bfloat16.h"
#include "float8.h"
#include "half.h"
#include "intn.h"
#include "mxfloat.h"

using namespace ml_dtypes;

#if !defined(__CCE__)
// float16
// using half = half;
// using bfloat16 = bfloat16;
// float8

using float8_e3m4 = float8_e3m4;
using float8_e4m3 = float8_e4m3;
using float8_e4m3fn = float8_e4m3fn;
using float8_e4m3fnuz = float8_e4m3fnuz;
using float8_e4m3b11fnuz = float8_e4m3b11fnuz;
using float8_e5m2 = float8_e5m2;
using float8_e5m2fnuz = float8_e5m2fnuz;
using float8_e8m0fnu = float8_e8m0fnu;
// mxfloat
using float6_e2m3fn = float6_e2m3fn;
using float6_e3m2fn = float6_e3m2fn;
// float4
using float4_e2m1fn = float4_e2m1fn;
// intn
using int1 = int1;
using int2 = int2;
using int4 = int4;
using uint1 = uint1;
using uint2 = uint2;
using uint4 = uint4;
#endif