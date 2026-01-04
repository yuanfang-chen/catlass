#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import sys
import torch
import torch_npu
import numpy as np
from ml_dtypes import bfloat16
from enum import Enum
import torch.nn.functional as F

WORKSPACE = os.getcwd()

os.environ["WORKSPACE"] = WORKSPACE
os.environ["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
os.environ["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"

class CacheMode(Enum):
    CACHE_MODE_PA_BSND = 0
    CACHE_MODE_PA_NZ = 1

    def __repr__(self) -> str:
        return self.__name__

class OpParam:
    def __init__(self) -> None:
        self.b = 0
        self.s = 0
        self.he = 0
        self.headNum = 0
        self.blockNum = 0
        self.blockSize = 0
        self.cacheMode = CacheMode.CACHE_MODE_PA_BSND
        self.np_dtype = np.float16
        self.torch_dtype = torch.float16
        self.weightDkvKrDqFormat = 0
        self.weightUqQrFormat = 0
        self.weightUkFormat = 0
        self.rmsnorm_epsilon_cq = 0.000001
        self.rmsnorm_epsilon_ckv = 0.000001

    def __str__(self) -> str:
        return f"n: {self.n}, he: {self.he}, headNum: {self.headNum} \n"

def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align

def transdata(nd_mat, block_size: tuple = (16, 16)) -> torch.Tensor:
    r = round_up(nd_mat.shape[0], block_size[0])
    c = round_up(nd_mat.shape[1], block_size[1])
    r_pad = r - nd_mat.shape[0]
    c_pad = c - nd_mat.shape[1]
    nd_mat = F.pad(nd_mat, ((0, r_pad, 0, c_pad)))
    nz_mat = torch.permute(
        torch.reshape(nd_mat, (r // block_size[0], block_size[0], c // block_size[1], block_size[1])), [2, 0, 1, 3]
    )
    nz_mat = torch.reshape(nz_mat, (nz_mat.shape[0], nz_mat.shape[1] * nz_mat.shape[2], nz_mat.shape[3]))
    return nz_mat

def transdata_3d(nd_mat, block_size: tuple = (16, 16)) -> torch.Tensor:
    if nd_mat.ndim != 3:
        raise ValueError("Expected a 3-dimensional input array.")
    B, K, N = nd_mat.shape
    processed_slices = []

    for batch_index in range(B):
        current_slice = nd_mat[batch_index]
        nz_mat = transdata(current_slice, block_size)
        processed_slices.append(nz_mat)

    result = torch.stack(processed_slices, axis=0)
    return result

def binary_sum(x) -> torch.Tensor:
    current_dim = 64
    while current_dim > 1:
        # 按每两个元素分组求和
        # (n, current_dim, 1) -> (n, current_dim // 2, 2)
        x = x.reshape(x.size(0), current_dim // 2, 2)
        # 对最后一个维度求和
        x = x.sum(dim=-1)  # (n, current_dim // 2)
        current_dim //= 2
    return x

def reduce_sum(x) -> torch.Tensor:
    row, col = x.shape
    # 将第二维按 64 切分成几个小张量
    split_tensors = torch.split(x, 64, dim=1)
    tmp_sum = split_tensors[0].clone()
    for i in range(1, col // 64):
        tmp_sum = tmp_sum + split_tensors[i]
    sum_out = binary_sum(tmp_sum)
    return sum_out

def RmsNormQuantGolden(x, epsilon, gamma) -> (torch.Tensor, torch.Tensor):
    one = torch.tensor((1.0), dtype=torch.float)
    int_max = torch.tensor((127.0), dtype=torch.float)
    epsilon = torch.tensor((epsilon), dtype=torch.float)
    avgFactor = one / torch.tensor((x.shape[-1]), dtype=torch.float)
    x = x.to(torch.float)
    square_sum = reduce_sum(torch.square(x)) * avgFactor
    rms = one / torch.sqrt(square_sum + epsilon)
    rmsNorm = x * rms * gamma.to(torch.float)
    scaleOut, _ = torch.max(torch.abs(rmsNorm), axis=-1, keepdims=True)
    scaleOut = scaleOut / int_max
    rmsNormQuant = rmsNorm * (one / scaleOut)
    rmsNormQuant = rmsNormQuant.to(torch.half)
    rmsNormQuant = torch.min(torch.max(rmsNormQuant, torch.tensor(-128, dtype = torch.half)), torch.tensor(127, dtype = torch.half))
    return torch.round(rmsNormQuant).to(torch.int8), scaleOut

def QuantGolden(x) -> (torch.Tensor, torch.Tensor):
    one = torch.tensor((1.0), dtype=torch.float)
    int_max = torch.tensor((127.0), dtype=torch.float)
    x = x.to(torch.float)
    scaleOut, _ = torch.max(torch.abs(x), axis=-1, keepdims=True)
    scaleOut = scaleOut / int_max
    rmsNormQuant = x * (one / scaleOut)
    rmsNormQuant = rmsNormQuant.to(torch.half)
    rmsNormQuant = torch.min(torch.max(rmsNormQuant, torch.tensor(-128, dtype = torch.half)), torch.tensor(127, dtype = torch.half))
    return torch.round(rmsNormQuant).to(torch.int8), scaleOut

def RmsNormGolden(x, epsilon, gamma, cacheMode) -> torch.Tensor:
    dtype = x.dtype
    one = torch.tensor((1.0), dtype=torch.float)
    epsilon = torch.tensor((epsilon), dtype=torch.float)
    avgFactor = one / torch.tensor((x.shape[-1]), dtype=torch.float)
    x = x.to(torch.float)
    square_sum = reduce_sum(torch.square(x)) * avgFactor
    rms = one / torch.sqrt(square_sum + epsilon)
    rmsNorm = x * rms * gamma.to(torch.float)
    rmsNorm = rmsNorm.to(dtype)
    return rmsNorm

def RopeKGolden(input, sin, cos) -> torch.Tensor:
    dtype = input.dtype
    N, Dr = input.shape
    input = input.to(torch.float32).reshape(N, int(Dr / 2), 2).transpose(2, 1).reshape(N, Dr)
    first_half, second_half = torch.chunk(input, 2, dim=1)
    processed_k_split = torch.cat((-second_half, first_half), dim=1)
    out = input * cos.to(torch.float32) + processed_k_split * sin.to(torch.float32)
    return out.to(dtype)

def ConvergenceGolden(input, keyCache, cache_index, cacheMode, num, fenxin, loop, blockNum, blockSize) -> torch.Tensor:
    if cacheMode == CacheMode.CACHE_MODE_PA_NZ:
        keyCache = keyCache.flatten()
    stride = blockSize * fenxin
    for i in range(len(cache_index)):
        slot_idx = cache_index[i]
        if (slot_idx < 0):
            continue
        outer_idx = slot_idx // blockSize
        inner_idx = slot_idx % blockSize

        if cacheMode == CacheMode.CACHE_MODE_PA_NZ:
            for j in range(loop):
                startIdx = inner_idx * fenxin + j * stride + outer_idx * blockSize * num
                keyCache[startIdx: startIdx + fenxin] = input[i][j * fenxin : (j+1) * fenxin]
        else:
            keyCache[outer_idx][inner_idx] = input[i]
    if cacheMode == CacheMode.CACHE_MODE_PA_NZ:
        keyCache = keyCache.reshape(blockNum, blockSize, 1, num)
    return keyCache

def RmsNormAndRopeConvergenceGolden(s3_1, epsilon, gamma, rope_sin, rope_cos, cache_index, cacheMode, kv_cache, kr_cache, blockNum, blockSize) -> (torch.Tensor, torch.Tensor):
    split_sizes = [512, 64]  # 指定分割的大小
    s3_1_1, s3_1_2 = torch.split(s3_1, split_sizes, dim=1)
    rmsNormOut = RmsNormGolden(s3_1_1, epsilon, gamma, cacheMode)
    ropeOut = RopeKGolden(s3_1_2, rope_sin, rope_cos)

    kv_cache = ConvergenceGolden(rmsNormOut, kv_cache, cache_index, cacheMode, 512, 16, 32, blockNum, blockSize)
    kr_cache = ConvergenceGolden(ropeOut, kr_cache, cache_index, cacheMode, 64, 16, 4, blockNum, blockSize)
    return kv_cache, kr_cache

def MatmulW8A8Golden(x, w) -> torch.Tensor:
    mmOut = torch.matmul(x.to(torch.float32), w.to(torch.float32))
    return mmOut.to(torch.int32)

def MatmulEinSumRopeQGolden(s4_1, weight_uk, input, sin, cos, cacheMode) -> (torch.Tensor, torch.Tensor):
    dtype = input.dtype
    n, headNum, _ = input.shape
    input = input.to(torch.float32).reshape(n * headNum, 64)
    sin = sin.to(torch.float32)
    cos = cos.to(torch.float32)

    pad_sin = torch.tile(sin, (1, headNum))
    pad_cos = torch.tile(cos, (1, headNum))
    N, Dr = input.shape
    input = input.reshape(N, int(Dr / 2), 2).transpose(2, 1).reshape(N, Dr)
    first_half, second_half = torch.chunk(input, 2, dim=1)
    processed_k_split = torch.cat((-second_half, first_half), dim=1)
    query_rope_out = input.reshape(n, headNum * 64) * pad_cos + processed_k_split.reshape(n, headNum * 64) * pad_sin
    query_rope_out = query_rope_out.reshape(n, headNum, 64)
    query_rope_out = query_rope_out.to(dtype)
    
    s4_1 = torch.permute(s4_1, (1,0,2))
    query_out = torch.permute(torch.matmul(s4_1.npu(), weight_uk.npu()).cpu(), (1,0,2))
    return query_out, query_rope_out

def gen_testcase(param: OpParam) -> None:
    b, s, he, headNum, blockNum, blockSize = param.b, param.s, param.he, param.headNum, param.blockNum, param.blockSize
    cacheMode = param.cacheMode
    np_dtype, torch_dtype = param.np_dtype, param.torch_dtype
    weightDkvKrDqFormat, weightUqQrFormat, weightUkFormat = param.weightDkvKrDqFormat, param.weightUqQrFormat, param.weightUkFormat
    rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv = param.rmsnorm_epsilon_cq, param.rmsnorm_epsilon_ckv

    token_x_numpy = np.random.uniform(-10, 10, size=(b, s, he)).astype(np_dtype)
    weight_dkv_kr_dq_numpy = np.random.uniform(-2, 2, size=(he, 2112)).astype(np.int8)
    dequant_scale_w_dkv_kr_dq_numpy = np.random.uniform(-10, 10, size=(2112)).astype(np.float32)
    rmsNormGammaCq_numpy = np.random.uniform(-10, 10, size=(1536)).astype(np_dtype)
    weight_uq_qr_numpy = np.random.uniform(-2, 2, size=(1536, headNum * 192)).astype(np.int8)
    dequant_scale_w_uq_qr_numpy = np.random.uniform(-10, 10, size=(headNum * 192)).astype(np.float32)
    weight_uk_numpy = np.random.uniform(-2, 2, size=(headNum, 128, 512)).astype(np_dtype)
    quant_scale_ckr_numpy = np.random.uniform(-1, 1, size=(1, 64)).astype(np.float32)
    rmsNormGammaCkv_numpy = np.random.uniform(-10, 10, size=(512)).astype(np_dtype)
    rope_sin_numpy = np.random.uniform(-1, 1, size=(b, s, 64)).astype(np_dtype)
    rope_cos_numpy = np.random.uniform(-1, 1, size=(b, s, 64)).astype(np_dtype)
    cache_index_numpy = np.random.choice(blockNum * blockSize, (b, s), replace=False).astype(np.int64)
    quant_scale_ckv_numpy = np.random.uniform(-10, 10, size=(1, 512)).astype(np.float32)
    kv_cache_numpy = np.random.uniform(-10, 10, size=(blockNum, blockSize, 1, 512)).astype(np_dtype)
    kr_cache_numpy = np.random.uniform(-10, 10, size=(blockNum, blockSize, 1, 64)).astype(np_dtype)
    dequant_scale_x_numpy = np.random.uniform(0.001, 1, size=(b, s, 1)).astype(np.float32)

    token_x = torch.from_numpy(token_x_numpy.astype(np.float32)).to(torch_dtype).reshape(b * s, he)
    weight_dkv_kr_dq = torch.from_numpy(weight_dkv_kr_dq_numpy).to(torch.int8)
    dequant_scale_w_dkv_kr_dq = torch.from_numpy(dequant_scale_w_dkv_kr_dq_numpy).to(torch.float32)
    rmsNormGammaCq = torch.from_numpy(rmsNormGammaCq_numpy.astype(np.float32)).to(torch_dtype)
    weight_uq_qr = torch.from_numpy(weight_uq_qr_numpy).to(torch.int8)
    dequant_scale_w_uq_qr = torch.from_numpy(dequant_scale_w_uq_qr_numpy).to(torch.float32)
    weight_uk = torch.from_numpy(weight_uk_numpy.astype(np.float32)).to(torch_dtype)
    quant_scale_ckr = torch.from_numpy(quant_scale_ckr_numpy).to(torch.float32)
    rmsNormGammaCkv = torch.from_numpy(rmsNormGammaCkv_numpy.astype(np.float32)).to(torch_dtype)
    rope_sin = torch.from_numpy(rope_sin_numpy.astype(np.float32)).to(torch_dtype).reshape(b * s, 64)
    rope_cos = torch.from_numpy(rope_cos_numpy.astype(np.float32)).to(torch_dtype).reshape(b * s, 64)
    cache_index = torch.from_numpy(cache_index_numpy).to(torch.int64).reshape(b * s)
    quant_scale_ckv = torch.from_numpy(quant_scale_ckv_numpy).to(torch.float32)
    kv_cache = torch.from_numpy(kv_cache_numpy.astype(np.float32)).to(torch_dtype)
    kr_cache = torch.from_numpy(kr_cache_numpy.astype(np.float32)).to(torch_dtype)
    dequant_scale_x = torch.from_numpy(dequant_scale_x_numpy).to(torch.float32).reshape(b * s, 1)

    # 保存输入
    os.makedirs("data", exist_ok=True)
    token_x_numpy.tofile("data/token_x.bin")
    if weightDkvKrDqFormat == 0:
        weight_dkv_kr_dq_numpy.tofile("data/weight_dkv_kr_dq.bin")
    else:
        save_weight_dkv_kr_dq = transdata(weight_dkv_kr_dq, (16,32))
        save_weight_dkv_kr_dq.numpy().tofile("data/weight_dkv_kr_dq.bin")

    dequant_scale_w_dkv_kr_dq_numpy.tofile("data/dequant_scale_w_dkv_kr_dq.bin")
    rmsNormGammaCq_numpy.tofile("data/rmsNormGammaCq.bin")
    if weightUqQrFormat == 0:
        weight_uq_qr_numpy.tofile("data/weight_uq_qr.bin")
    else:
        save_weight_uq_qr = transdata(weight_uq_qr, (16,32))
        save_weight_uq_qr.numpy().tofile("data/weight_uq_qr.bin")
    
    dequant_scale_w_uq_qr_numpy.tofile("data/dequant_scale_w_uq_qr.bin")
    if weightUkFormat == 0:
        weight_uk_numpy.tofile("data/weight_uk.bin")
    else:
        save_weight_uk = transdata_3d(weight_uk)
        save_weight_uk.to(torch.float32).numpy().astype(np_dtype).tofile("data/weight_uk.bin")

    quant_scale_ckr_numpy.tofile("data/quant_scale_ckr.bin")
    rmsNormGammaCkv_numpy.tofile("data/rmsNormGammaCkv.bin")
    rope_sin_numpy.tofile("data/rope_sin.bin")
    rope_cos_numpy.tofile("data/rope_cos.bin")
    cache_index_numpy.tofile("data/cache_index.bin")
    quant_scale_ckv_numpy.tofile("data/quant_scale_ckv.bin")
    kv_cache_numpy.tofile("data/kv_cache.bin")
    kr_cache_numpy.tofile("data/kr_cache.bin")
    dequant_scale_x_numpy.tofile("data/dequant_scale_x.bin")

    s1, scale1 = QuantGolden(token_x)
    s2 = MatmulW8A8Golden(s1, weight_dkv_kr_dq)
    perTokenDescale1 = scale1.expand(-1, 2112)
    s3 = (s2.to(torch.float32) * dequant_scale_w_dkv_kr_dq * perTokenDescale1).to(torch_dtype)

    split_sizes = [576, 1536]  # 指定分割的大小
    s3_1, s3_2 = torch.split(s3, split_sizes, dim=1)
    kv_cache_out, kr_cache_out = RmsNormAndRopeConvergenceGolden(s3_1, rmsnorm_epsilon_ckv, rmsNormGammaCkv, rope_sin, rope_cos, cache_index, cacheMode, kv_cache, kr_cache, blockNum, blockSize)
    s1, scale2 = RmsNormQuantGolden(s3_2, rmsnorm_epsilon_cq, rmsNormGammaCq)

    s2 = MatmulW8A8Golden(s1, weight_uq_qr)
    perTokenDescale2 = scale2.expand(-1, headNum * 192)
    s4 = (s2.to(torch.float32) * dequant_scale_w_uq_qr * perTokenDescale2).to(torch_dtype)
    s5 = torch.cat((scale1, scale2), dim=0)

    # MatmulEinSum & RopeQ
    s4 = s4.reshape(b * s, headNum, 192)
    split_sizes = [128, 64]  # 指定分割的大小
    s4_1, s4_2 = torch.split(s4, split_sizes, dim=2)
    query_out, query_rope_out = MatmulEinSumRopeQGolden(s4_1, weight_uk, s4_2, rope_sin, rope_cos, cacheMode)
    dequant_scale_q_nope = torch.zeros(b * s).to(torch.float32)

    # 保存输出
    s1.numpy().astype(np.int8).tofile("data/goldenS1.bin")
    s2.numpy().astype(np.int32).tofile("data/goldenS2.bin")
    s3.to(torch.float32).numpy().astype(np.float32).tofile("data/goldenS3.bin")
    s4.to(torch.float32).numpy().astype(np.float32).tofile("data/goldenS4.bin")
    s5.numpy().astype(np.float32).tofile("data/goldenS5.bin")
    query_out.to(torch.float32).numpy().astype(np.float32).tofile("data/query_out.bin")
    kv_cache_out.to(torch.float32).numpy().astype(np.float32).tofile("data/kv_cache_out.bin")
    query_rope_out.to(torch.float32).numpy().astype(np.float32).tofile("data/query_rope_out.bin")
    kr_cache_out.to(torch.float32).numpy().astype(np.float32).tofile("data/kr_cache_out.bin")
    dequant_scale_q_nope.numpy().tofile("data/dequant_scale_q_nope.bin")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    helper = "python3 gen_data.py $n $he $headNum $blockNum $cacheMode $dtype $weightDkvKrDqFormat $weightUqQrFormat \
            $weightUkFormat [--epsilon_cq $rmsnorm_epsilon_cq --epsilon_ckv $rmsnorm_epsilon_ckv]"
    param = OpParam()
    param.b = int(sys.argv[1])
    param.s = int(sys.argv[2])
    param.he = int(sys.argv[3])
    param.headNum = int(sys.argv[4])
    param.blockNum = int(sys.argv[5])
    param.blockSize = int(sys.argv[6])
    cacheMode = int(sys.argv[7])
    dtype_str = sys.argv[8]   # Dtype: bfloat16 or float16
    param.weightDkvKrDqFormat = int(sys.argv[9])
    param.weightUqQrFormat = int(sys.argv[10])
    param.weightUkFormat = int(sys.argv[11])
    if len(sys.argv) >= 14:
        flag = sys.argv[12]
        if flag == "--epsilon_cq":
            param.rmsnorm_epsilon_cq = float(sys.argv[13])
        elif flag == "--epsilon_ckv":
            param.rmsnorm_epsilon_ckv = float(sys.argv[13])
        else:
            print(helper)
            sys.exit()
    if len(sys.argv) >= 16:
        flag = sys.argv[14]
        if flag == "--epsilon_cq":
            param.rmsnorm_epsilon_cq = float(sys.argv[15])
        elif flag == "--epsilon_ckv":
            param.rmsnorm_epsilon_ckv = float(sys.argv[15])
        else:
            print(helper)
            sys.exit()

    if cacheMode == 0:
        param.cacheMode = CacheMode.CACHE_MODE_PA_BSND
    elif cacheMode == 1:
        param.cacheMode = CacheMode.CACHE_MODE_PA_NZ

    if dtype_str == "float16":
        param.np_dtype = np.float16
        param.torch_dtype = torch.float16
    elif dtype_str == "bfloat16":
        param.np_dtype = bfloat16
        param.torch_dtype = torch.bfloat16

    gen_testcase(param)