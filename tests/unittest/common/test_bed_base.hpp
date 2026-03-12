#ifndef CATLASS_UNITTEST_COMMON_TEST_BED_BASE_HPP
#define CATLASS_UNITTEST_COMMON_TEST_BED_BASE_HPP

#include <acl/acl.h>
namespace Catlass::test {

struct TestBedBase {
    aclrtStream stream{nullptr};

    TestBedBase()
    {
        aclrtCreateStream(&stream);
    }

    ~TestBedBase()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
    }
};

} // namespace Catlass::test

#endif // CATLASS_UNITTEST_TEST_BED_BASE_HPP