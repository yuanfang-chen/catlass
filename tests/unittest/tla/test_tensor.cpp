#include <gtest/gtest.h>

#include "tla/tensor.hpp"

using namespace tla;

struct BuiltinTensorStub {
    using PrimType = int;
}

namespace AscendC
{
    enum TPosition {
        STUB = 0,
    };
}

TEST(tla_tensor, struct_tensor)
{
    BuiltinTensorStub builtinTensor;
    Layout<2> layout;
    Coord<2> coord;
    Tensor<BuiltinTensorStub, Layout<2>, Coord<2>, AscendC::TPosition::STUB> tensor(builtinTensor, layout, coord);
}
