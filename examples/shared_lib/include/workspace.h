/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>

#include <acl/acl.h>

namespace CatlassKernel {
namespace Workspace {
using MallocFunc = std::function<int(void *, size_t)>;
using FreeFunc = std::function<int(void *)>;

/**
 * @brief Set the workspace memory allocation function.
 *
 * Allows the user to override the default allocation behavior with a custom function.
 *
 * @param MallocFunc Function pointer of type MallocFunc.
 * @return ACL_SUCCESS if set successfully, ACL_ERROR_INVALID_PARAM otherwise.
 */
aclError setMallocFunc(MallocFunc newFunc);
/**
 * @brief Set the workspace memory free function.
 *
 * Allows the user to override the default free behavior with a custom function.
 *
 * @param FreeFunc Function pointer of type FreeFunc.
 * @return ACL_SUCCESS if set successfully, ACL_ERROR_INVALID_PARAM otherwise.
 */
aclError setFreeFunc(FreeFunc newFunc);
/**
 * @brief Allocate workspace memory.
 *
 * Uses the currentMallocFunc to allocate device memory.
 *
 * @param ptr Pointer to the pointer that will receive the allocated memory address.
 * @param size Size in bytes to allocate.
 * @return ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM otherwise.
 */
aclError malloc(void *Ptr, size_t Size);
/**
 * @brief Free workspace memory.
 *
 * Uses the currentFreeFunc to free device memory.
 *
 * @param ptr Pointer to the memory to free.
 * @return ACL_SUCCESS on success, ACL_ERROR_INVALID_PARAM otherwise.
 */
aclError free(void *Ptr);
} // namespace Workspace
} // namespace CatlassKernel