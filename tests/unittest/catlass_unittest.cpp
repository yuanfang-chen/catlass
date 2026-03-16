#include <acl/acl.h>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <iostream>

// 通过环境变量 CATLASS_SKIP_DEVICE_INIT=1 完全跳过 ACL 初始化，仅跑不依赖 NPU 的测试时避免卡死
static bool skipDeviceInit()
{
    const char* v = std::getenv("CATLASS_SKIP_DEVICE_INIT");
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0);
}

int main()
{
    bool useDevice = !skipDeviceInit();
    uint32_t deviceCount = 0;

    if (useDevice) {
        std::cerr << "[catlass_unittest] before aclInit\n" << std::flush;
        aclInit(nullptr);
        std::cerr << "[catlass_unittest] after aclInit\n" << std::flush;

        aclError getCountRet = aclrtGetDeviceCount(&deviceCount);
        std::cerr << "[catlass_unittest] aclrtGetDeviceCount => " << getCountRet << ", count=" << deviceCount << "\n"
                  << std::flush;
        if (getCountRet != ACL_SUCCESS || deviceCount == 0) {
            deviceCount = 0;
        }

        if (deviceCount > 0) {
            std::cerr << "[catlass_unittest] before aclrtSetDevice(0)\n" << std::flush;
            aclrtSetDevice(0);
            std::cerr << "[catlass_unittest] after aclrtSetDevice(0)\n" << std::flush;
        }
    } else {
        std::cerr << "[catlass_unittest] CATLASS_SKIP_DEVICE_INIT set, skipping all ACL init\n" << std::flush;
    }

    std::cerr << "[catlass_unittest] before InitGoogleTest\n" << std::flush;
    ::testing::InitGoogleTest();
    std::cerr << "[catlass_unittest] before RUN_ALL_TESTS\n" << std::flush;
    int ret = RUN_ALL_TESTS();
    std::cerr << "[catlass_unittest] after RUN_ALL_TESTS\n" << std::flush;

    if (useDevice && deviceCount > 0) {
        aclrtResetDevice(0);
    }
    if (useDevice) {
        aclFinalize();
    }
    return ret;
}