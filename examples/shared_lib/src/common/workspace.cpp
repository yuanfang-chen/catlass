/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "workspace.h"

#include <functional>

#include <acl/acl.h>

namespace CatlassKernel {
namespace Workspace {

/**
 * @brief Default workspace memory allocation function.
 *
 * Allocates a chunk of device memory using aclrtMalloc with ACL_MEM_MALLOC_HUGE_ONLY as the policy.
 *
 * @param ptr Pointer to the pointer that will receive the allocated memory address.
 * @param size Size in bytes to allocate.
 * @return ACL_SUCCESS on success.
 */
__attribute__((visibility("hidden"))) int defaultMallocFunc(void *ptr, size_t size)
{
    return aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_ONLY);
}

static MallocFunc currentMallocFunc = defaultMallocFunc;

/**
 * @brief Default workspace memory free function.
 *
 * Frees device memory previously allocated by aclrtMalloc.
 *
 * @param ptr Pointer to the memory to free.
 * @return ACL_SUCCESS on success.
 */
__attribute__((visibility("hidden"))) int defaultFreeFunc(void *ptr)
{
    return aclrtFree(&ptr);
}

static FreeFunc currentFreeFunc = defaultFreeFunc;

aclError setMallocFunc(MallocFunc MallocFunc)
{
    if (MallocFunc == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    currentMallocFunc = MallocFunc;
    return ACL_SUCCESS;
};

aclError setFreeFunc(FreeFunc FreeFunc)
{
    if (FreeFunc == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    currentFreeFunc = FreeFunc;
    return ACL_SUCCESS;
};

aclError malloc(void *ptr, size_t size)
{
    int ret = currentMallocFunc(ptr, size);
    return ret == 0 ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
};

aclError free(void *ptr)
{
    int ret = currentFreeFunc(ptr);
    return ret == 0 ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
};

} // namespace Workspace
} // namespace CatlassKernel