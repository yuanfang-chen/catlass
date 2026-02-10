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

namespace Catlass::golden::compute {

template <typename ElementA, typename LayoutA, typename ElementB, typename LayoutB, typename ElementC, typename LayoutC>
void Matmul(
    const GemmCoord &problemShape,
    const ElementA *dataA,
    const LayoutA &layoutA,
    const ElementB *dataB,
    const LayoutB &layoutB,
    ElementC *dataC,
    const LayoutC &layoutC
)
{
    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = layoutC.GetOffset(MakeCoord(i, j));
            ElementC accumulator = 0;
            for (uint32_t k = 0; k < problemShape.k(); ++k) {
                size_t offsetA = layoutA.GetOffset(MakeCoord(i, k));
                size_t offsetB = layoutB.GetOffset(MakeCoord(k, j));
                accumulator += static_cast<ElementC>(dataA[offsetA]) * static_cast<ElementC>(dataB[offsetB]);
            }
            dataC[offsetC] = static_cast<ElementC>(accumulator);
        }
    }
}

template <class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC, class LayoutC, class ElementBias>
void MatmulBias(
    const GemmCoord &problemShape,
    const ElementA *dataA,
    const LayoutA &layoutA,
    const ElementB *dataB,
    const LayoutB &layoutB,
    ElementC *dataC,
    const LayoutC &layoutC,
    const ElementBias *dataBias
)
{
    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = layoutC.GetOffset(MakeCoord(i, j));
            ElementC accumulator = static_cast<ElementC>(dataBias[j]);
            for (uint32_t k = 0; k < problemShape.k(); ++k) {
                size_t offsetA = layoutA.GetOffset(MakeCoord(i, k));
                size_t offsetB = layoutB.GetOffset(MakeCoord(k, j));
                accumulator += static_cast<ElementC>(dataA[offsetA]) * static_cast<ElementC>(dataB[offsetB]);
            }
            dataC[offsetC] = accumulator;
        }
    }
}

template <
    class ElementA,
    class LayoutA,
    class ElementB,
    class LayoutB,
    class ElementBias,
    class LayoutBias,
    class ElementC,
    class LayoutC>
void Gemm(
    const GemmCoord &problemShape,
    const ElementA *dataA,
    const LayoutA &layoutA,
    const ElementB *dataB,
    const LayoutB &layoutB,
    const ElementBias *dataBias,
    const LayoutBias &layoutBias,
    ElementC *dataC,
    const LayoutC &layoutC,
    const float alpha = 1.0f,
    const float beta = 1.0f
)
{
    Matmul(problemShape, dataA, layoutA, dataB, layoutB, dataBias, layoutBias, dataC, layoutC);
    for (uint32_t i = 0; i < problemShape.m(); ++i) {
        for (uint32_t j = 0; j < problemShape.n(); ++j) {
            size_t offsetC = layoutC.GetOffset(MakeCoord(i, j));
            dataC[offsetC] = static_cast<ElementC>(alpha) * static_cast<ElementC>(dataC[offsetC])
                             + static_cast<ElementC>(beta)
                                   * static_cast<ElementC>(dataBias[layoutBias.GetOffset(MakeCoord(i, j))]);
        }
    }
}
} // namespace Catlass::golden::compute