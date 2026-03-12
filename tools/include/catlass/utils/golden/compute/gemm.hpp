#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/utils/tensor.hpp"

namespace Catlass::golden::compute {

template <typename TensorA, typename TensorB, typename TensorC>
void Matmul(const GemmCoord &problemShape, const TensorA &A, const TensorB &B, TensorC &C)
{
    using LayoutA = typename TensorA::Layout;
    using LayoutB = typename TensorB::Layout;
    using LayoutC = typename TensorC::Layout;
    using ElementA = typename TensorA::Element;
    using ElementB = typename TensorB::Element;
    using ElementC = typename TensorC::Element;

    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = C.layout.GetOffset(MakeCoord(i, j));
            ElementC accumulator = 0;
            for (uint32_t k = 0; k < problemShape.k(); ++k) {
                size_t offsetA = A.layout.GetOffset(MakeCoord(i, k));
                size_t offsetB = B.layout.GetOffset(MakeCoord(k, j));
                accumulator += static_cast<ElementC>(A.hostPtr[offsetA]) * static_cast<ElementC>(B.hostPtr[offsetB]);
            }
            C.hostPtr[offsetC] = static_cast<ElementC>(accumulator);
        }
    }
}

template <typename TensorA, typename TensorB, typename TensorC, typename TensorBias>
void MatmulBias(const GemmCoord &problemShape, const TensorA &A, const TensorB &B, TensorC &C, const TensorBias &Bias)
{
    using LayoutA = typename TensorA::Layout;
    using LayoutB = typename TensorB::Layout;
    using LayoutC = typename TensorC::Layout;
    using LayoutBias = typename TensorBias::Layout;
    using ElementA = typename TensorA::Element;
    using ElementB = typename TensorB::Element;
    using ElementC = typename TensorC::Element;
    using ElementBias = typename TensorBias::Element;

    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = C.layout.GetOffset(MakeCoord(i, j));
            // For bias, assume vector length == N, so Bias.hostPtr[j]
            ElementC accumulator = static_cast<ElementC>(Bias.hostPtr[j]);
            for (uint32_t k = 0; k < problemShape.k(); ++k) {
                size_t offsetA = A.layout.GetOffset(MakeCoord(i, k));
                size_t offsetB = B.layout.GetOffset(MakeCoord(k, j));
                accumulator += static_cast<ElementC>(A.hostPtr[offsetA]) * static_cast<ElementC>(B.hostPtr[offsetB]);
            }
            C.hostPtr[offsetC] = accumulator;
        }
    }
}

template <typename TensorA, typename TensorB, typename TensorBias, typename TensorC>
void Gemm(
    const GemmCoord &problemShape,
    const TensorA &A,
    const TensorB &B,
    const TensorBias &Bias,
    TensorC &C,
    const float alpha = 1.0f,
    const float beta = 1.0f
)
{
    using LayoutC = typename TensorC::Layout;
    using LayoutBias = typename TensorBias::Layout;
    using ElementC = typename TensorC::Element;

    MatmulBias(problemShape, A, B, C, Bias);
    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = C.layout.GetOffset(MakeCoord(i, j));
            size_t offsetBias = Bias.layout.GetOffset(MakeCoord(i, j));
            C.hostPtr[offsetC] = static_cast<ElementC>(alpha) * static_cast<ElementC>(C.hostPtr[offsetC])
                                 + static_cast<ElementC>(beta) * static_cast<ElementC>(Bias.hostPtr[offsetBias]);
        }
    }
}

} // namespace Catlass::golden::compute