#!/usr/bin/env python3
"""
Example 50: A5 FP8 Dual Scale Matmul 自动化测试脚本
支持同精度(FP8)与升精度(FP32)双重比较机制
支持单条测试和CSV批量测试

用法:
    # 单条测试
    python run_test.py <m> <n> <k> <trans_a> <trans_b> <device_id>
    
    # CSV批量测试
    python run_test.py --csv <csv_file_path> [--dtype <half|bf16|float>]
    
示例:
    python run_test.py 256 256 128 0 0 0
    python run_test.py --csv test_cases.csv --dtype float
    python run_test.py --csv test_cases.csv --dtype bf16

CSV文件格式:
    m,n,k,trans_a,trans_b,device_id
    256,256,128,0,0,0
    512,512,256,0,0,0
    1024,1024,512,1,0,0
"""

import os
import argparse
import sys
import logging
import numpy as np
from typing import List, Dict, Tuple
import subprocess
import csv
from datetime import datetime

np.random.seed(66)


def gen_data(m, n, k, trans_a, trans_b):
    """
    生成 FP8 矩阵乘法的测试数据
    返回: FP8精度数据、FP32升精度数据、以及对应的scales
    """
    from ml_dtypes import float8_e4m3fn
    import torch
    np.set_printoptions(threshold=np.inf, linewidth=200, precision=4, suppress=True)
    torch.set_printoptions(
    threshold=float('inf'),  # 显示所有元素
    linewidth=200,           # 每行宽度
    precision=6,             # 小数精度
    sci_mode=False           # 禁用科学计数法
    )
    print(f"Generating data for M={m}, N={n}, K={k}, TransA={trans_a}, TransB={trans_b}")
    print("Output Format: Matrix (FP8_E4M3), Scale (FP8_E4M3)")

    os.makedirs('./input', exist_ok=True)
    os.makedirs('./golden', exist_ok=True)
    os.makedirs('./data', exist_ok=True)

    shape_a = (k, m) if trans_a else (m, k)
    shape_b = (n, k) if trans_b else (k, n)

    torch.manual_seed(0)
    a_fp32_upgrade = torch.randn(shape_a, dtype=torch.float32) * 2
    b_fp32_upgrade = torch.randn(shape_b, dtype=torch.float32) * 2

    a_math_upgrade = a_fp32_upgrade.t() if trans_a else a_fp32_upgrade
    b_math_upgrade = b_fp32_upgrade.t() if trans_b else b_fp32_upgrade

    FP8_MAX = 448.0
    
    if trans_a:
        a_max = a_fp32_upgrade.abs().max(dim=0).values
    else:
        a_max = a_fp32_upgrade.abs().max(dim=1).values

    a_max[a_max == 0] = 1.0
    a_scale_fp32 = a_max / FP8_MAX

    a_scale_view = a_scale_fp32.view(1, -1) if trans_a else a_scale_fp32.view(-1, 1)
    a_fp8_sim = a_fp32_upgrade / a_scale_view

    if trans_b:
        b_max = b_fp32_upgrade.abs().max(dim=1).values
    else:
        b_max = b_fp32_upgrade.abs().max(dim=0).values

    b_max[b_max == 0] = 1.0
    b_scale_fp32 = b_max / FP8_MAX

    b_scale_view = b_scale_fp32.view(-1, 1) if trans_b else b_scale_fp32.view(1, -1)
    b_fp8_sim = b_fp32_upgrade / b_scale_view

    a_fp8_np = a_fp8_sim.numpy().astype(float8_e4m3fn)
    b_fp8_np = b_fp8_sim.numpy().astype(float8_e4m3fn)
    a_scale_fp8_np = a_scale_fp32.numpy().astype(float8_e4m3fn)
    b_scale_fp8_np = b_scale_fp32.numpy().astype(float8_e4m3fn)
    
    a_fp8_np_float = a_fp8_np.astype(np.float32)
    b_fp8_np_float = b_fp8_np.astype(np.float32)
    a_scale_fp8_np_float = a_scale_fp8_np.astype(np.float32)
    b_scale_fp8_np_float = b_scale_fp8_np.astype(np.float32)
 
    a_fp8_np.view(np.int8).tofile('./input/a_8.bin')
    b_fp8_np.view(np.int8).tofile('./input/b_8.bin')
    a_scale_fp8_np.view(np.int8).tofile('./input/a_scale.bin')
    b_scale_fp8_np.view(np.int8).tofile('./input/b_scale.bin')
    
    print("Data generation done.")
    
    return (
        a_fp8_np_float, b_fp8_np_float,
        a_scale_fp8_np_float, b_scale_fp8_np_float,
        a_math_upgrade.numpy(), b_math_upgrade.numpy(),
        a_scale_fp32.numpy(), b_scale_fp32.numpy()
    )


def compute_golden(a_data, b_data, a_scale, b_scale, trans_a, trans_b):
    """
    计算 golden 结果
    out = (a_data * a_scale) @ (b_data * b_scale)
    """
    m = a_data.shape[0]
    n = b_data.shape[1] if not trans_b else b_data.shape[0]
    
    if trans_a:
        a_scale_broadcast = a_scale[np.newaxis, :]
        a_scale_broadcast = np.broadcast_to(a_scale_broadcast, a_data.shape)
        a_dequant = a_data * a_scale_broadcast
        a_dequant = a_dequant.T
    else:
        a_scale_broadcast = a_scale[:, np.newaxis]
        a_scale_broadcast = np.broadcast_to(a_scale_broadcast, a_data.shape)
        a_dequant = a_data * a_scale_broadcast
    
    if trans_b:
        b_scale_broadcast = b_scale[:, np.newaxis]
        b_scale_broadcast = np.broadcast_to(b_scale_broadcast, b_data.shape)
        b_dequant = b_data * b_scale_broadcast
        b_dequant = b_dequant.T
    else:
        b_scale_broadcast = b_scale[np.newaxis, :]
        b_scale_broadcast = np.broadcast_to(b_scale_broadcast, b_data.shape)
        b_dequant = b_data * b_scale_broadcast
    
    c_fp32 = np.matmul(a_dequant, b_dequant)
    return c_fp32


def compare_data(
        result,
        golden,
        compute_num: int, 
        valid_num: int 
) -> List[int]:
    """
    逐元素比较结果与golden
    根据 compute_num (k) 确定 rtol 阈值
    返回错误元素的索引列表
    """
    res_arr = np.array(result[:valid_num], dtype=np.float32)
    gold_arr = np.array(golden[:valid_num], dtype=np.float32)

    compute_num_threshold = 2048
    rtol_general = 1.0 / 256
    rtol_over_threshold = 1.0 / 128
    rtol_over_very_high_compute_num = 1.0 / 32
    rtol = rtol_general if compute_num < compute_num_threshold else rtol_over_threshold if compute_num < 10 * compute_num_threshold else rtol_over_very_high_compute_num

    diff = np.abs(res_arr - gold_arr)

    threshold = rtol * np.maximum(1.0, np.abs(gold_arr))
    
    error_mask = diff > threshold
    error_indices = np.where(error_mask)[0].tolist()

    rel_diff = diff / (np.abs(gold_arr) + 1e-7)

    rel_diff_max = rel_diff.max()
    diff_max = diff.max()
    rel_diff_id = rel_diff.argmax()
    diff_id = diff.argmax()

    print(f"rel_diff = {rel_diff_max}")
    print(f"diff = {diff_max}")
    print(f"相对误差最大值的坐标 = {rel_diff_id}")
    print(f"绝对误差最大值的坐标 = {diff_id}")
    print(f"calc at rel_diff max = {res_arr[rel_diff_id]}")
    print(f"golden at rel_diff max = {gold_arr[rel_diff_id]}")
    print(f"calc at diff max = {res_arr[diff_id]}")
    print(f"golden at diff max = {gold_arr[diff_id]}")

    if error_indices:
        print(f"\n错误元素详情 (共 {len(error_indices)} 个，抽样显示 100 个):")
        print(f"{'Index':>10} {'Result':>15} {'Golden':>15} {'Diff':>15} {'RelDiff':>15}")
        print("-" * 75)
        sample_size = min(100, len(error_indices))
        sampled_indices = np.random.choice(error_indices, size=sample_size, replace=False)
        for idx in sorted(sampled_indices):
            print(f"{idx:>10} {res_arr[idx]:>15.6f} {gold_arr[idx]:>15.6f} {diff[idx]:>15.6f} {rel_diff[idx]:>15.6f}")

        print(f"\n错误下标连续范围:")
        error_idx_arr = np.array(sorted(error_indices))
        ranges = []
        if len(error_idx_arr) > 0:
            start = error_idx_arr[0]
            end = error_idx_arr[0]
            for i in range(1, len(error_idx_arr)):
                if error_idx_arr[i] == end + 1:
                    end = error_idx_arr[i]
                else:
                    ranges.append((start, end))
                    start = error_idx_arr[i]
                    end = error_idx_arr[i]
            ranges.append((start, end))
        
        print(f"{'范围':>25} {'数量':>10} {'占比':>10}")
        print("-" * 50)
        for start, end in ranges:
            count = end - start + 1
            pct = count / len(error_indices) * 100 if error_indices else 0
            if start == end:
                print(f"[{start}]".rjust(25) + f" {count:>10} {pct:>9.2f}%")
            else:
                print(f"[{start} - {end}]".rjust(25) + f" {count:>10} {pct:>9.2f}%")

        print(f"\n错误下标分布区间:")
        idx_max = valid_num - 1
        bins = [0, idx_max * 0.1, idx_max * 0.2, idx_max * 0.3, idx_max * 0.4, 
                idx_max * 0.5, idx_max * 0.6, idx_max * 0.7, idx_max * 0.8, 
                idx_max * 0.9, idx_max + 1]
        labels = ['0%-10%', '10%-20%', '20%-30%', '30%-40%', '40%-50%', 
                  '50%-60%', '60%-70%', '70%-80%', '80%-90%', '90%-100%']
        counts = [0] * (len(bins) - 1)
        for idx in error_idx_arr:
            for i in range(len(bins) - 1):
                if bins[i] <= idx < bins[i + 1]:
                    counts[i] += 1
                    break
        print(f"{'区间':>15} {'数量':>10} {'占比':>10}")
        print("-" * 40)
        for i, (label, count) in enumerate(zip(labels, counts)):
            pct = count / len(error_indices) * 100 if error_indices else 0
            print(f"{label:>15} {count:>10} {pct:>9.2f}%")

    return error_indices


def compare_data_with_coords(
        result,
        golden,
        compute_num: int,
        valid_num: int,
        m: int,
        n: int
) -> List[int]:
    """
    逐元素比较结果与golden，包含行列坐标分布统计
    根据 compute_num (k) 确定 rtol 阈值
    返回错误元素的索引列表
    """
    res_arr = np.array(result[:valid_num], dtype=np.float32)
    gold_arr = np.array(golden[:valid_num], dtype=np.float32)

    compute_num_threshold = 2048
    rtol_general = 1.0 / 256
    rtol_over_threshold = 1.0 / 128
    rtol_over_very_high_compute_num = 1.0 / 32
    rtol = rtol_general if compute_num < compute_num_threshold else rtol_over_threshold if compute_num < 10 * compute_num_threshold else rtol_over_very_high_compute_num

    diff = np.abs(res_arr - gold_arr)

    threshold = rtol * np.maximum(1.0, np.abs(gold_arr))
    
    error_mask = diff > threshold
    error_indices = np.where(error_mask)[0].tolist()

    rel_diff = diff / (np.abs(gold_arr) + 1e-7)

    rel_diff_max = rel_diff.max()
    diff_max = diff.max()
    rel_diff_id = rel_diff.argmax()
    diff_id = diff.argmax()

    print(f"rel_diff = {rel_diff_max}")
    print(f"diff = {diff_max}")
    print(f"相对误差最大值的坐标 = {rel_diff_id}")
    print(f"绝对误差最大值的坐标 = {diff_id}")
    print(f"calc at rel_diff max = {res_arr[rel_diff_id]}")
    print(f"golden at rel_diff max = {gold_arr[rel_diff_id]}")
    print(f"calc at diff max = {res_arr[diff_id]}")
    print(f"golden at diff max = {gold_arr[diff_id]}")

    if error_indices:
        print(f"\n错误元素详情 (共 {len(error_indices)} 个，抽样显示 100 个):")
        print(f"{'Index':>10} {'Row':>6} {'Col':>6} {'Result':>15} {'Golden':>15} {'Diff':>15} {'RelDiff':>15}")
        print("-" * 95)
        sample_size = min(100, len(error_indices))
        sampled_indices = np.random.choice(error_indices, size=sample_size, replace=False)
        for idx in sorted(sampled_indices):
            row = idx // n
            col = idx % n
            print(f"{idx:>10} {row:>6} {col:>6} {res_arr[idx]:>15.6f} {gold_arr[idx]:>15.6f} {diff[idx]:>15.6f} {rel_diff[idx]:>15.6f}")

        print(f"\n错误下标连续范围:")
        error_idx_arr = np.array(sorted(error_indices))
        ranges = []
        if len(error_idx_arr) > 0:
            start = error_idx_arr[0]
            end = error_idx_arr[0]
            for i in range(1, len(error_idx_arr)):
                if error_idx_arr[i] == end + 1:
                    end = error_idx_arr[i]
                else:
                    ranges.append((start, end))
                    start = error_idx_arr[i]
                    end = error_idx_arr[i]
            ranges.append((start, end))
        
        print(f"{'范围':>25} {'数量':>10} {'占比':>10}")
        print("-" * 50)
        for start, end in ranges:
            count = end - start + 1
            pct = count / len(error_indices) * 100 if error_indices else 0
            if start == end:
                print(f"[{start}]".rjust(25) + f" {count:>10} {pct:>9.2f}%")
            else:
                print(f"[{start} - {end}]".rjust(25) + f" {count:>10} {pct:>9.2f}%")

        print(f"\n错误下标分布区间:")
        idx_max = valid_num - 1
        bins = [0, idx_max * 0.1, idx_max * 0.2, idx_max * 0.3, idx_max * 0.4, 
                idx_max * 0.5, idx_max * 0.6, idx_max * 0.7, idx_max * 0.8, 
                idx_max * 0.9, idx_max + 1]
        labels = ['0%-10%', '10%-20%', '20%-30%', '30%-40%', '40%-50%', 
                  '50%-60%', '60%-70%', '70%-80%', '80%-90%', '90%-100%']
        counts = [0] * (len(bins) - 1)
        for idx in error_idx_arr:
            for i in range(len(bins) - 1):
                if bins[i] <= idx < bins[i + 1]:
                    counts[i] += 1
                    break
        print(f"{'区间':>15} {'数量':>10} {'占比':>10}")
        print("-" * 40)
        for i, (label, count) in enumerate(zip(labels, counts)):
            pct = count / len(error_indices) * 100 if error_indices else 0
            print(f"{label:>15} {count:>10} {pct:>9.2f}%")

        # 按行列坐标的分布统计
        print(f"\n按行坐标分布统计:")
        row_errors = [0] * m
        for idx in error_idx_arr:
            row = int(idx // n)
            if row < m:
                row_errors[row] += 1
        
        row_bins = [0, m * 0.1, m * 0.2, m * 0.3, m * 0.4, m * 0.5, 
                    m * 0.6, m * 0.7, m * 0.8, m * 0.9, m + 1]
        row_labels = ['Row 0-10%', 'Row 10-20%', 'Row 20-30%', 'Row 30-40%', 'Row 40-50%',
                      'Row 50-60%', 'Row 60-70%', 'Row 70-80%', 'Row 80-90%', 'Row 90-100%']
        row_counts = [0] * (len(row_bins) - 1)
        for row_idx, count in enumerate(row_errors):
            for i in range(len(row_bins) - 1):
                if row_bins[i] <= row_idx < row_bins[i + 1]:
                    row_counts[i] += count
                    break
        print(f"{'区间':>15} {'数量':>10} {'占比':>10}")
        print("-" * 40)
        for label, count in zip(row_labels, row_counts):
            pct = count / len(error_indices) * 100 if error_indices else 0
            print(f"{label:>15} {count:>10} {pct:>9.2f}%")

        print(f"\n按列坐标分布统计:")
        col_errors = [0] * n
        for idx in error_idx_arr:
            col = int(idx % n)
            if col < n:
                col_errors[col] += 1
        
        col_bins = [0, n * 0.1, n * 0.2, n * 0.3, n * 0.4, n * 0.5, 
                    n * 0.6, n * 0.7, n * 0.8, n * 0.9, n + 1]
        col_labels = ['Col 0-10%', 'Col 10-20%', 'Col 20-30%', 'Col 30-40%', 'Col 40-50%',
                      'Col 50-60%', 'Col 60-70%', 'Col 70-80%', 'Col 80-90%', 'Col 90-100%']
        col_counts = [0] * (len(col_bins) - 1)
        for col_idx, count in enumerate(col_errors):
            for i in range(len(col_bins) - 1):
                if col_bins[i] <= col_idx < col_bins[i + 1]:
                    col_counts[i] += count
                    break
        print(f"{'区间':>15} {'数量':>10} {'占比':>10}")
        print("-" * 40)
        for label, count in zip(col_labels, col_counts):
            pct = count / len(error_indices) * 100 if error_indices else 0
            print(f"{label:>15} {count:>10} {pct:>9.2f}%")

        # 找出错误最多的行和列
        max_row_errors = max(row_errors) if row_errors else 0
        max_col_errors = max(col_errors) if col_errors else 0
        if max_row_errors > 0:
            max_row_idx = row_errors.index(max_row_errors)
            print(f"\n错误最多的行: Row {max_row_idx}, 错误数: {max_row_errors}")
        if max_col_errors > 0:
            max_col_idx = col_errors.index(max_col_errors)
            print(f"错误最多的列: Col {max_col_idx}, 错误数: {max_col_errors}")

    return error_indices


def compute_rela_errors(result, golden):
    """计算相对误差指标: MARE, MERE, RMSE"""
    relative_errors = np.abs((result - golden) / (golden + 1e-7))
    mse = np.mean((result - golden) ** 2)
    return np.max(relative_errors), np.mean(relative_errors), np.sqrt(mse)


def compare_mare(mare_npu, mare_upgrade, dtype):
    """比较 MARE (最大绝对相对误差)"""
    if dtype == "half":
        err = 2 ** (-11)
    elif dtype == "bf16":
        err = 2 ** (-7)
    else:
        err = 2 ** (-12)
    res = True if (mare_npu / max(mare_upgrade, err)) < 10 else False
    return res


def compare_mere(mere_npu, mere_upgrade, dtype):
    """比较 MERE (平均绝对相对误差)"""
    if dtype == "half":
        err = 2 ** (-11)
    elif dtype == "bf16":
        err = 2 ** (-7)
    else:
        err = 2 ** (-12)
    res = True if (mere_npu / max(mere_upgrade, err)) < 2 else False
    return res


def compare_rmse(rmse_npu, rmse_upgrade, dtype):
    """比较 RMSE (均方根误差)"""
    if dtype == "half":
        err = 2 ** (-11)
    elif dtype == "bf16":
        err = 2 ** (-7)
    else:
        err = 2 ** (-12)
    res = True if (rmse_npu / max(rmse_upgrade, err)) < 2 else False
    return res


def get_dtype_input(dtype: str):
    """根据 dtype 字符串返回对应的 numpy 数据类型"""
    if dtype == "half":
        return np.float16
    elif dtype == "bf16":
        return np.dtype('bfloat16')
    elif dtype == "float":
        return np.float32
    else:
        raise ValueError(f"[ERROR] dtype must be 'half', 'bf16' or 'float', got: {dtype}")


def run_npu_op(m, n, k, device_id, dtype):
    """
    执行 NPU 算子
    返回: (success: bool, stdout: str, stderr: str)
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    upper = os.path.dirname(current_dir)
    upper_two = os.path.dirname(upper)
    op_name = "62_ascend950_fp8_epilogue_quant_matmul"
    op_path = os.path.join(upper_two, "output", "bin", op_name)
    
    if not os.path.exists(op_path):
        op_path = f"./{op_name}"
    
    if not os.path.exists(op_path):
        op_path = f"./build/{op_name}"
    
    if not os.path.exists(op_path):
        raise FileNotFoundError(f"找不到算子可执行文件: {op_name}")

    cmd = [op_path, str(m), str(n), str(k), str(device_id)]
    print(f"执行命令: {' '.join(cmd)}")
    
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )
    
    return result.returncode == 0, result.stdout, result.stderr


def run_single_test(m, n, k, trans_a, trans_b, device_id, dtype) -> Dict:
    """
    运行单个测试用例
    返回测试结果字典
    """
    result_info = {
        'm': m, 'n': n, 'k': k,
        'trans_a': trans_a, 'trans_b': trans_b,
        'device_id': device_id,
        'status': 'PENDING',
        'error_msg': '',
        'element_wise_pass': False,
        'element_wise_error_count': 0,
        'mare_pass': False,
        'mere_pass': False,
        'rmse_pass': False,
        'mare_npu': 0.0,
        'mere_npu': 0.0,
        'rmse_npu': 0.0,
        'mare_upgrade': 0.0,
        'mere_upgrade': 0.0,
        'rmse_upgrade': 0.0,
    }
    
    print("\n" + "=" * 70)
    print(f"[测试用例] M={m}, N={n}, K={k}, TransA={trans_a}, TransB={trans_b}")
    print("=" * 70)
    
    try:
        print("\n[Step 1] 生成测试数据...")
        (
            a_fp8, b_fp8,
            a_scale_fp8, b_scale_fp8,
            a_fp32, b_fp32,
            a_scale_fp32, b_scale_fp32
        ) = gen_data(m, n, k, trans_a, trans_b)
        
        print("\n[Step 2] 计算 Golden...")
        golden_same_precision = compute_golden(
            a_fp8, b_fp8, a_scale_fp8, b_scale_fp8, trans_a, trans_b
        )
        golden_upgrade = compute_golden(
            a_fp32, b_fp32, a_scale_fp32, b_scale_fp32, trans_a, trans_b
        )
        golden_upgrade.astype(np.float32).tofile('./golden/expected_data.bin')
        print("同精度 golden 计算完成 (FP8数据 + FP8 scale)")
        print("升精度 golden 计算完成 (FP32数据 + FP32 scale) 作为真值")
        
        print("\n[Step 3] 执行 NPU 算子...")
        success, stdout, stderr = run_npu_op(m, n, k, device_id, dtype)
        print(f"NPU op run log:\n{stdout}")
        if stderr:
            print(f"NPU op stderr:\n{stderr}")
        
        if not success:
            result_info['status'] = 'FAILED'
            result_info['error_msg'] = 'NPU operator execution failed'
            print("NPU 算子执行失败!")
            return result_info
        
        print("\n[Step 4] 读取并比较结果...")
        result_file = "./data/result.bin"
        if not os.path.exists(result_file):
            result_info['status'] = 'FAILED'
            result_info['error_msg'] = f'Result file not found: {result_file}'
            print(f"Error: {result_info['error_msg']}")
            return result_info
        
        dtype_input = get_dtype_input(dtype)
        result_data = np.fromfile(result_file, dtype=dtype_input).reshape(m, n)
        result_flat = result_data.flatten().astype(np.float32)
        golden_same_flat = golden_same_precision.flatten()
        golden_upgrade_flat = golden_upgrade.flatten()
        

        print(f"结果文件读取完成，包含 {len(result_flat)} 个元素")
        print(f"同精度 golden 包含 {len(golden_same_flat)} 个元素")
        print(f"升精度 golden 包含 {len(golden_upgrade_flat)} 个元素")
        print(f"result_flat 前 10 个元素: {result_flat[:10]}")
        print(f"升精度 golden 前 10 个元素: {golden_upgrade_flat[:10]}")
        print(f"同精度 golden 前 10 个元素: {golden_same_flat[:10]}")

        print("\n====== 逐元素相对误差比较 ======")
        print("------ NPU结果 vs 同精度Golden ------")
        error_indices_npu = compare_data_with_coords(result_flat, golden_same_flat, k, m * n, m, n)
        result_info['element_wise_error_count'] = len(error_indices_npu)
        result_info['element_wise_pass'] = len(error_indices_npu) == 0
        
        print("\n====== MARE/MERE/RMSE 指标比较 ======")
        print("NPU结果 vs 升精度Golden (作为真值):")
        mare_npu, mere_npu, rmse_npu = compute_rela_errors(result_flat, golden_upgrade_flat)
        print(f"  MARE: {mare_npu:.6e}")
        print(f"  MERE: {mere_npu:.6e}")
        print(f"  RMSE: {rmse_npu:.6e}")
        
        print("\n同精度Golden vs 升精度Golden (作为理论下限):")
        mare_upgrade, mere_upgrade, rmse_upgrade = compute_rela_errors(
            golden_same_flat, golden_upgrade_flat
        )
        print(f"  MARE: {mare_upgrade:.6e}")
        print(f"  MERE: {mere_upgrade:.6e}")
        print(f"  RMSE: {rmse_upgrade:.6e}")
        
        result_info['mare_npu'] = mare_npu
        result_info['mere_npu'] = mere_npu
        result_info['rmse_npu'] = rmse_npu
        result_info['mare_upgrade'] = mare_upgrade
        result_info['mere_upgrade'] = mere_upgrade
        result_info['rmse_upgrade'] = rmse_upgrade
        
        print(f"\n------ 开始比较 ------")
        result_info['mare_pass'] = compare_mare(mare_npu, mare_upgrade, dtype)
        result_info['mere_pass'] = compare_mere(mere_npu, mere_upgrade, dtype)
        result_info['rmse_pass'] = compare_rmse(rmse_npu, rmse_upgrade, dtype)
        
        print(f"MARE: {'PASS' if result_info['mare_pass'] else 'FAIL'}")
        print(f"MERE: {'PASS' if result_info['mere_pass'] else 'FAIL'}")
        print(f"RMSE: {'PASS' if result_info['rmse_pass'] else 'FAIL'}")
        
        all_pass = (result_info['element_wise_pass'] and 
                    result_info['mare_pass'] and 
                    result_info['mere_pass'] and 
                    result_info['rmse_pass'])
        
        if all_pass:
            result_info['status'] = 'PASSED'
            print("\n✓ 测试通过!")
        else:
            result_info['status'] = 'FAILED'
            failed_items = []
            if not result_info['element_wise_pass']:
                failed_items.append(f"element_wise({result_info['element_wise_error_count']} errors)")
            if not result_info['mare_pass']:
                failed_items.append("MARE")
            if not result_info['mere_pass']:
                failed_items.append("MERE")
            if not result_info['rmse_pass']:
                failed_items.append("RMSE")
            result_info['error_msg'] = f"Failed: {', '.join(failed_items)}"
            print(f"\n✗ 测试失败: {result_info['error_msg']}")
        
        print("\n------ end compare ------")
        
    except Exception as e:
        result_info['status'] = 'ERROR'
        result_info['error_msg'] = str(e)
        print(f"\n✗ 测试异常: {e}")
        import traceback
        traceback.print_exc()
    
    return result_info


def read_csv_cases(csv_path: str) -> List[Dict]:
    """
    读取 CSV 文件中的测试用例
    CSV 格式: m,n,k,trans_a,trans_b,device_id
    """
    cases = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            case = {
                'm': int(row.get('m', row.get('M', 0))),
                'n': int(row.get('n', row.get('N', 0))),
                'k': int(row.get('k', row.get('K', 0))),
                'trans_a': int(row.get('trans_a', row.get('TransA', 0))),
                'trans_b': int(row.get('trans_b', row.get('TransB', 0))),
                'device_id': int(row.get('device_id', row.get('DeviceId', 0))),
            }
            cases.append(case)
    return cases


def print_summary(results: List[Dict], elapsed_time: float):
    """打印测试摘要"""
    print("\n" + "=" * 70)
    print("测试摘要")
    print("=" * 70)
    
    total = len(results)
    passed = sum(1 for r in results if r['status'] == 'PASSED')
    failed = sum(1 for r in results if r['status'] == 'FAILED')
    error = sum(1 for r in results if r['status'] == 'ERROR')
    
    print(f"总用例数: {total}")
    print(f"通过: {passed}")
    print(f"失败: {failed}")
    print(f"错误: {error}")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    print(f"通过率: {passed/total*100:.1f}%" if total > 0 else "N/A")
    
    print("\n详细结果:")
    print(f"{'M':>8} {'N':>8} {'K':>8} {'TA':>4} {'TB':>4} {'Status':>10} {'Error/Info'}")
    print("-" * 70)
    for r in results:
        status_str = r['status']
        info = r.get('error_msg', '')
        if r['status'] == 'PASSED':
            info = f"MARE={r['mare_npu']:.2e}"
        print(f"{r['m']:>8} {r['n']:>8} {r['k']:>8} {r['trans_a']:>4} {r['trans_b']:>4} "
              f"{status_str:>10} {info}")
    
    print("=" * 70)


def save_results_to_csv(results: List[Dict], output_path: str):
    """保存测试结果到 CSV 文件"""
    fieldnames = ['m', 'n', 'k', 'trans_a', 'trans_b', 'device_id', 'status', 
                  'error_msg', 'element_wise_pass', 'element_wise_error_count',
                  'mare_pass', 'mere_pass', 'rmse_pass',
                  'mare_npu', 'mere_npu', 'rmse_npu',
                  'mare_upgrade', 'mere_upgrade', 'rmse_upgrade']
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, '') for k in fieldnames})
    
    print(f"\n详细结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="A5 FP8 Dual Scale Matmul 自动化测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 单条测试
  python run_test.py 256 256 128 0 0 0
  
  # CSV批量测试
  python run_test.py --csv test_cases.csv --dtype float
  python run_test.py --csv test_cases.csv --dtype bf16
  python run_test.py --csv test_cases.csv --output results.csv
        """
    )
    
    parser.add_argument('m', type=int, nargs='?', help='矩阵 M 维度')
    parser.add_argument('n', type=int, nargs='?', help='矩阵 N 维度')
    parser.add_argument('k', type=int, nargs='?', help='矩阵 K 维度')
    parser.add_argument('trans_a', type=int, nargs='?', default=0, help='A 是否转置 (0/1)')
    parser.add_argument('trans_b', type=int, nargs='?', default=0, help='B 是否转置 (0/1)')
    parser.add_argument('device_id', type=int, nargs='?', default=0, help='设备 ID')
    
    parser.add_argument('--csv', type=str, help='CSV 测试用例文件路径')
    parser.add_argument('--dtype', type=str, default="float", help='数据类型 (half/bf16/float)')
    parser.add_argument('--output', type=str, default="test_results.csv", 
                        help='测试结果输出 CSV 文件路径')
    
    args = parser.parse_args()
    
    if args.csv:
        if not os.path.exists(args.csv):
            print(f"Error: CSV file not found: {args.csv}")
            sys.exit(1)
        
        print(f"读取 CSV 文件: {args.csv}")
        cases = read_csv_cases(args.csv)
        print(f"共读取 {len(cases)} 个测试用例")
        
        results = []
        start_time = datetime.now()
        
        for i, case in enumerate(cases, 1):
            print(f"\n\n[{i}/{len(cases)}] 开始测试...")
            result = run_single_test(
                case['m'], case['n'], case['k'],
                case['trans_a'], case['trans_b'],
                case['device_id'], args.dtype
            )
            results.append(result)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        print_summary(results, elapsed)
        save_results_to_csv(results, args.output)
        
        failed_count = sum(1 for r in results if r['status'] != 'PASSED')
        if failed_count > 0:
            sys.exit(1)
    
    else:
        if args.m is None or args.n is None or args.k is None:
            parser.print_help()
            print("\nError: 必须提供 m, n, k 参数，或使用 --csv 指定 CSV 文件")
            sys.exit(1)
        
        result = run_single_test(
            args.m, args.n, args.k,
            args.trans_a, args.trans_b,
            args.device_id, args.dtype
        )
        
        if result['status'] != 'PASSED':
            sys.exit(1)


if __name__ == "__main__":
    main()
