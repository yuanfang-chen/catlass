#include <acl/acl.h>
#include <gtest/gtest.h>

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    ::testing::InitGoogleTest();
    int ret = RUN_ALL_TESTS();
    aclrtResetDevice(0);
    aclFinalize();
    return ret;
}