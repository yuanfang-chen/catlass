#ifndef CATLASS_UTILS_TENSOR_HPP
#define CATLASS_UTILS_TENSOR_HPP

#include <acl/acl.h>

namespace Catlass {

template <typename Element_, typename Layout_>
struct HostTensor {
    using Layout = Layout_;
    using Element = Element_;

    Element *hostPtr{nullptr};
    Element *devicePtr{nullptr};
    Layout layout;

    explicit HostTensor(Layout layout)
    {
        this->layout = layout;
        aclrtMallocHost(reinterpret_cast<void **>(&hostPtr), this->layout.Capacity() * sizeof(Element));
    }

    ~HostTensor()
    {
        if (hostPtr != nullptr) {
            aclrtFreeHost(hostPtr);
            hostPtr = nullptr;
        }
        if (devicePtr != nullptr) {
            aclrtFree(devicePtr);
            devicePtr = nullptr;
        }
    }

    HostTensor(HostTensor const &) = delete;
    HostTensor &operator=(HostTensor const &) = delete;

    aclError syncToDevice()
    {
        size_t bytes = layout.Capacity() * sizeof(Element);
        if (devicePtr == nullptr) {
            aclrtMalloc(reinterpret_cast<void **>(&devicePtr), bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        return aclrtMemcpy(devicePtr, bytes, hostPtr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    aclError syncToHost()
    {
        if (devicePtr == nullptr) {
            return ACL_ERROR_INVALID_PARAM;
        }
        size_t bytes = layout.Capacity() * sizeof(Element);
        return aclrtMemcpy(hostPtr, bytes, devicePtr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
};

} // namespace Catlass

#endif // CATLASS_UTILS_TENSOR_HPP