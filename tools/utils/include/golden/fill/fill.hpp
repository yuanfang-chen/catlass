#include <cstdlib>
#include <ctime>

namespace Catlass::golden::fill {

template <class Element>
void Fill(Element *data, size_t size, Element value)
{
    for (size_t i = 0; i < size; ++i) {
        data[i] = value;
    }
}
template <class Element>
void Uniform(Element *data, size_t size, Element low, Element high)
{
    if (low == high) {
        Fill(data, size, low);
        return;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = low + static_cast<Element>(rand() / static_cast<double>(RAND_MAX)) * (high - low);
    }
}
} // namespace Catlass::golden::fill