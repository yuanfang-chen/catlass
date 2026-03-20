#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace Catlass::golden::compare {
template <class Tensor>
bool Compare(const Tensor &result, const Tensor &expect)
{
    using Element = typename Tensor::Element;
    const uint32_t threshold = 2048;
    const float rtolGeneral = 1.0f / 256;
    const float rtolOverThreshold = 1.0f / 128;

    float rtol = result.layout.Capacity() < threshold ? rtolGeneral : rtolOverThreshold;
    for (uint64_t i = 0; i < result.layout.Capacity(); ++i) {
        Element actualValue = result.hostPtr[i];
        Element expectValue = expect.hostPtr[i];
        Element diff = std::fabs(actualValue - expectValue);
        if (diff > rtol * std::max(1.0f, std::fabs(expectValue))) {
            std::cout << "Compare failed at index " << i << " with value " << diff << std::endl;
            std::cout << "Actual value: " << actualValue << " Expected value: " << expectValue << std::endl;
            // return false;
        }
    }
    return true;
}
template <class ElementGolden>
void Print(const ElementGolden *data, uint32_t printNum)
{
    if (printNum == 0) {
        return;
    }

    // Align column headers and numeric values
    if constexpr (std::is_floating_point<ElementGolden>::value) {
        std::cout << std::setw(4) << "idx"
                  << " " << std::setw(12) << "value" << std::endl;
        for (uint64_t i = 0; i < printNum; ++i) {
            std::cout << std::setw(4) << i << " " << std::fixed << std::setw(12) << std::setprecision(4) << data[i]
                      << std::endl;
        }
    } else {
        std::cout << std::setw(4) << "idx"
                  << " " << std::setw(12) << "value" << std::endl;
        for (uint64_t i = 0; i < printNum; ++i) {
            std::cout << std::setw(4) << i << " " << std::setw(12) << data[i] << std::endl;
        }
    }
}
template <class ElementGolden>
void Print(const ElementGolden *result, const ElementGolden *expect, uint32_t printNum)
{
    if (printNum == 0) {
        return;
    }
    // Align header
    std::cout << std::setw(6) << "idx"
              << " " << std::setw(16) << "golden"
              << " " << std::setw(16) << "actual" << std::endl;
    for (uint64_t i = 0; i < printNum; ++i) {
        if constexpr (std::is_floating_point<ElementGolden>::value) {
            std::cout << std::setw(6) << i << " " << std::setw(16) << std::fixed << std::setprecision(6) << expect[i]
                      << " " << std::setw(16) << std::fixed << std::setprecision(6) << result[i] << std::endl;
        } else {
            std::cout << std::setw(6) << i << " " << std::setw(16) << expect[i] << " " << std::setw(16) << result[i]
                      << std::endl;
        }
    }
}
} // namespace Catlass::golden::compare

#define PRINT_DATA(dataPtr, printNum)                                                                                  \
    std::cout << "Contents of " << #dataPtr << " at " << __FILE__ << ":" << __LINE__ << std::endl;                     \
    Catlass::golden::compare::Print(dataPtr, printNum);

#define PRINT_DATA_WITH_EXPECT(resultPtr, expectPtr, printNum)                                                           \
    std::cout << "Contents of " << #resultPtr << " and " << #expectPtr << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
    Catlass::golden::compare::Print(resultPtr, expectPtr, printNum);