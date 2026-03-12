#include <cstdlib>
#include <ctime>

#include "catlass/utils/tensor.hpp"
namespace Catlass::golden::fill {
using Catlass::HostTensor;
enum class FillType {
    ZEROS = 0,
    ONES = 1,
    RANDOM_UNIFORM = 2
};

template <typename Tensor>
void Fill(Tensor &tensor, typename Tensor::Element value)
{
    using Element = typename Tensor::Element;
    size_t size = tensor.layout.Capacity();
    for (size_t i = 0; i < size; ++i) {
        tensor.hostPtr[i] = value;
    }
}

template <typename Tensor>
void Zeros(Tensor &tensor)
{
    Fill(tensor, static_cast<typename Tensor::Element>(0));
}

template <typename Tensor>
void Ones(Tensor &tensor)
{
    Fill(tensor, static_cast<typename Tensor::Element>(1));
}

template <typename Tensor>
void Uniform(Tensor &tensor, typename Tensor::Element low, typename Tensor::Element high)
{
    using Element = typename Tensor::Element;
    size_t size = tensor.layout.Capacity();
    if (low == high) {
        Fill(tensor, low);
        return;
    }
    for (size_t i = 0; i < size; ++i) {
        tensor.hostPtr[i] = low + static_cast<Element>(rand() / static_cast<double>(RAND_MAX)) * (high - low);
    }
}
} // namespace Catlass::golden::fill