#!/usr/bin/env python3
"""
Example 51: A5 FP4 Dual Scale Matmul 自动化测试脚本
支持同精度(FP4)与升精度(FP32)双重比较机制
支持单条测试和CSV批量测试

用法:
    # 单条测试
    python run_test.py <m> <n> <k> <trans_a> <trans_b> <device_id>
    
    # CSV批量测试
    python run_test.py --csv <csv_file_path> [--dtype <half|float>]
    
示例:
    python run_test.py 256 256 128 0 0 0
    python run_test.py --csv test_cases.csv --dtype float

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
    生成 FP4 矩阵乘法的测试数据
    返回: FP4精度数据、FP32升精度数据、以及对应的scales
    """
    from ml_dtypes import float8_e4m3fn, float4_e2m1fn
    import torch
    
    print(f"Generating data for M={m}, N={n}, K={k}, TransA={trans_a}, TransB={trans_b}")
    print("Output Format: Matrix (fp4_E2M1), Scale (fp8_E4M3)")

    os.makedirs('./input', exist_ok=True)
    os.makedirs('./golden', exist_ok=True)
    os.makedirs('./data', exist_ok=True)

    # 1. 定义形状
    shape_a = (k, m) if trans_a else (m, k)
    shape_b = (n, k) if trans_b else (k, n)

    # 2. 生成随机数据 (升精度 FP32)
    torch.manual_seed(0)
    a_fp32_upgrade = torch.randn(shape_a, dtype=torch.float32) * 2
    b_fp32_upgrade = torch.randn(shape_b, dtype=torch.float32) * 2

    # 3. 处理转置逻辑 (Math View)
    a_math_upgrade = a_fp32_upgrade.t() if trans_a else a_fp32_upgrade
    b_math_upgrade = b_fp32_upgrade.t() if trans_b else b_fp32_upgrade

    # 4. 计算 Scales (基于升精度数据)
    FP4_MAX = 6.0
    
    # --- 处理 A (Per-Token / Per-Row) ---
    if trans_a:
        a_max = a_fp32_upgrade.abs().max(dim=0).values  # (M,)
    else:
        a_max = a_fp32_upgrade.abs().max(dim=1).values  # (M,)

    a_max[a_max == 0] = 1.0
    a_scale_fp32 = a_max / FP4_MAX  # FP32 Scale (升精度)

    a_scale_view = a_scale_fp32.view(1, -1) if trans_a else a_scale_fp32.view(-1, 1)
    a_fp4_sim = a_fp32_upgrade / a_scale_view

    # --- 处理 B (Per-Channel / Per-Col) ---
    if trans_b:
        b_max = b_fp32_upgrade.abs().max(dim=1).values  # (N,)
    else:
        b_max = b_fp32_upgrade.abs().max(dim=0).values  # (N,)

    b_max[b_max == 0] = 1.0
    b_scale_fp32 = b_max / FP4_MAX  # FP32 Scale (升精度)

    b_scale_view = b_scale_fp32.view(-1, 1) if trans_b else b_scale_fp32.view(1, -1)
    b_fp4_sim = b_fp32_upgrade / b_scale_view

    # 5. 转换为低精度格式 (同精度)
    # 数据矩阵 -> FP4
    a_fp4_np = a_fp4_sim.numpy().astype(float4_e2m1fn)
    b_fp4_np = b_fp4_sim.numpy().astype(float4_e2m1fn)
    # Scale -> FP8
    a_scale_fp8_np = a_scale_fp32.numpy().astype(float8_e4m3fn)
    b_scale_fp8_np = b_scale_fp32.numpy().astype(float8_e4m3fn)
    
    # 转回float32用于计算
    a_fp4_np_float = a_fp4_np.astype(np.float32)
    b_fp4_np_float = b_fp4_np.astype(np.float32)
    a_scale_fp8_np_float = a_scale_fp8_np.astype(np.float32)
    b_scale_fp8_np_float = b_scale_fp8_np.astype(np.float32)

    # 6. 保存数据
    def pack_fp4_to_int8(fp4_array):
        """将 fp4 数组打包成 int8 数组，每两个 fp4 打包成一个字节"""
        flat = fp4_array.flatten()
        if len(flat) % 2 != 0:
            flat = np.concatenate([flat, np.array([0], dtype=flat.dtype)])
        low = flat[0::2].view(np.uint8) & 0x0F
        high = flat[1::2].view(np.uint8) & 0x0F
        packed = (high << 4) | low
        return packed.astype(np.int8)

    a_fp4_packed = pack_fp4_to_int8(a_fp4_np)
    b_fp4_packed = pack_fp4_to_int8(b_fp4_np)

    a_fp4_packed.tofile('./input/a_4.bin')
    b_fp4_packed.tofile('./input/b_4.bin')
    a_scale_fp8_np.view(np.int8).tofile('./input/a_scale4.bin')
    b_scale_fp8_np.view(np.int8).tofile('./input/b_scale4.bin')
    
    print("Data generation done.")
    
    # 返回同精度数据和升精度数据
    return (
        a_fp4_np_float, b_fp4_np_float,           # 同精度数据 (FP4 cast to FP32)
        a_scale_fp8_np_float, b_scale_fp8_np_float, # 同精度scale (FP8 cast to FP32)
        a_math_upgrade.numpy(), b_math_upgrade.numpy(),  # 升精度数据 (FP32)
        a_scale_fp32.numpy(), b_scale_fp32.numpy()       # 升精度scale (FP32)
    )


def compute_golden(a_data, b_data, a_scale, b_scale, trans_a, trans_b):
    """
    计算 golden 结果
    out = (a_data * a_scale) @ (b_data * b_scale)
    """
    m = a_data.shape[0]
    n = b_data.shape[1] if not trans_b else b_data.shape[0]
    
    # 反量化 A (per-token/row)
    if trans_a:
        # A 是 (K, M)，转置后 (M, K)，scale 是 (M,)
        a_scale_broadcast = a_scale[np.newaxis, :]  # (1, M) -> broadcast to (K, M)
        a_scale_broadcast = np.broadcast_to(a_scale_broadcast, a_data.shape)
        a_dequant = a_data * a_scale_broadcast
        a_dequant = a_dequant.T  # (M, K)
    else:
        # A 是 (M, K)，scale 是 (M,)
        a_scale_broadcast = a_scale[:, np.newaxis]  # (M, 1) -> broadcast to (M, K)
        a_scale_broadcast = np.broadcast_to(a_scale_broadcast, a_data.shape)
        a_dequant = a_data * a_scale_broadcast
    
    # 反量化 B (per-channel/col)
    if trans_b:
        # B 是 (N, K)，转置后 (K, N)，scale 是 (N,)
        b_scale_broadcast = b_scale[:, np.newaxis]  # (N, 1) -> broadcast to (N, K)
        b_scale_broadcast = np.broadcast_to(b_scale_broadcast, b_data.shape)
        b_dequant = b_data * b_scale_broadcast
        b_dequant = b_dequant.T  # (K, N)
    else:
        # B 是 (K, N)，scale 是 (N,)
        b_scale_broadcast = b_scale[np.newaxis, :]  # (1, N) -> broadcast to (K, N)
        b_scale_broadcast = np.broadcast_to(b_scale_broadcast, b_data.shape)
        b_dequant = b_data * b_scale_broadcast
    
    # 矩阵乘法
    c_fp32 = np.matmul(a_dequant, b_dequant)
    return c_fp32


def compare_data(
        result,         # 实际计算得到的结果
        golden,         # 预期结果
        compute_num: int, 
        valid_num: int 
) -> List[int]:
    """
    逐元素比较结果与golden
    根据 compute_num (k) 确定 rtol 阈值
    返回错误元素的索引列表
    """
    # 1. 统一转换为 numpy 数组并截取有效部分，确保精度为 float32 或更高
    res_arr = np.array(result[:valid_num], dtype=np.float32)
    gold_arr = np.array(golden[:valid_num], dtype=np.float32)

    # 2. 确定相对误差标准
    compute_num_threshold = 2048
    rtol_general = 1.0 / 256
    rtol_over_threshold = 1.0 / 128
    rtol = rtol_general if compute_num < compute_num_threshold else rtol_over_threshold

    # 3. 向量化计算绝对误差 (diff)
    diff = np.abs(res_arr - gold_arr)

    # 4. 向量化校验误差标准: diff > rtol * max(1.0, |expect_value|)
    threshold = rtol * np.maximum(1.0, np.abs(gold_arr))
    
    # 找到所有不满足条件的索引
    error_mask = diff > threshold
    error_indices = np.where(error_mask)[0].tolist()

    # 5. 统计信息计算 (直接利用已经算好的 diff)
    rel_diff = diff / (np.abs(gold_arr) + 1e-7)

    # 获取最大值及其索引
    rel_diff_max = rel_diff.max()
    diff_max = diff.max()
    rel_diff_id = rel_diff.argmax()
    diff_id = diff.argmax()

    # 打印结果
    print(f"rel_diff = {rel_diff_max}")
    print(f"diff = {diff_max}")
    print(f"相对误差最大值的坐标 = {rel_diff_id}")
    print(f"绝对误差最大值的坐标 = {diff_id}")
    print(f"calc at rel_diff max = {res_arr[rel_diff_id]}")
    print(f"golden at rel_diff max = {gold_arr[rel_diff_id]}")
    print(f"calc at diff max = {res_arr[diff_id]}")
    print(f"golden at diff max = {gold_arr[diff_id]}")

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
    else:
        err = 2 ** (-12)
    res = True if (mare_npu / max(mare_upgrade, err)) < 10 else False
    return res


def compare_mere(mere_npu, mere_upgrade, dtype):
    """比较 MERE (平均绝对相对误差)"""
    if dtype == "half":
        err = 2 ** (-11)
    else:
        err = 2 ** (-12)
    res = True if (mere_npu / max(mere_upgrade, err)) < 2 else False
    return res


def compare_rmse(rmse_npu, rmse_upgrade, dtype):
    """比较 RMSE (均方根误差)"""
    if dtype == "half":
        err = 2 ** (-11)
    else:
        err = 2 ** (-12)
    res = True if (rmse_npu / max(rmse_upgrade, err)) < 2 else False
    return res


def run_npu_op(m, n, k, device_id):
    """
    执行 NPU 算子
    返回: (success: bool, stdout: str, stderr: str)
    """
    # 获取算子路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    upper = os.path.dirname(current_dir)
    upper_two = os.path.dirname(upper)
    op_name = "61_ascend950_fp4_mx_matmul_pertoken_perchannel"
    op_path = os.path.join(upper_two, "output", "bin", op_name)
    
    # 如果找不到，尝试当前目录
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
    
    # 校验约束
    if k % 2 != 0:
        result_info['status'] = 'FAILED'
        result_info['error_msg'] = f"K={k} must be even for fp4x2 format"
        print(f"Error: {result_info['error_msg']}")
        return result_info
    
    if n % 2 != 0:
        result_info['status'] = 'FAILED'
        result_info['error_msg'] = f"N={n} must be even for fp4x2 format"
        print(f"Error: {result_info['error_msg']}")
        return result_info
    
    try:
        # 1. 生成测试数据
        print("\n[Step 1] 生成测试数据...")
        (
            a_fp4, b_fp4,
            a_scale_fp8, b_scale_fp8,
            a_fp32, b_fp32,
            a_scale_fp32, b_scale_fp32
        ) = gen_data(m, n, k, trans_a, trans_b)
        
        # 2. 计算 Golden
        print("\n[Step 2] 计算 Golden...")
        golden_same_precision = compute_golden(
            a_fp4, b_fp4, a_scale_fp8, b_scale_fp8, trans_a, trans_b
        )
        golden_upgrade = compute_golden(
            a_fp32, b_fp32, a_scale_fp32, b_scale_fp32, trans_a, trans_b
        )
        golden_upgrade.astype(np.float32).tofile('./golden/expected_data4.bin')
        print("同精度 golden 计算完成 (FP4数据 + FP8 scale)")
        print("升精度 golden 计算完成 (FP32数据 + FP32 scale) 作为真值")
        
        # 3. 执行 NPU 算子
        print("\n[Step 3] 执行 NPU 算子...")
        success, stdout, stderr = run_npu_op(m, n, k, device_id)
        print(f"NPU op run log:\n{stdout}")
        if stderr:
            print(f"NPU op stderr:\n{stderr}")
        
        if not success:
            result_info['status'] = 'FAILED'
            result_info['error_msg'] = 'NPU operator execution failed'
            print("NPU 算子执行失败!")
            return result_info
        
        # 4. 读取 NPU 结果并比较
        print("\n[Step 4] 读取并比较结果...")
        result_file = "./data/result.bin"
        if not os.path.exists(result_file):
            result_info['status'] = 'FAILED'
            result_info['error_msg'] = f'Result file not found: {result_file}'
            print(f"Error: {result_info['error_msg']}")
            return result_info
        
        result_data = np.fromfile(result_file, dtype=np.float32).reshape(m, n)
        result_flat = result_data.flatten()
        golden_same_flat = golden_same_precision.flatten()
        golden_upgrade_flat = golden_upgrade.flatten()
        

        print(f"结果文件读取完成，包含 {len(result_flat)} 个元素")
        print(f"同精度 golden 包含 {len(golden_same_flat)} 个元素")
        print(f"升精度 golden 包含 {len(golden_upgrade_flat)} 个元素")
        print(f"result_flat 前 10 个元素: {result_flat[:10]}")
        print(f"升精度 golden 前 10 个元素: {golden_upgrade_flat[:10]}")
        print(f"同精度 golden 前 10 个元素: {golden_same_flat[:10]}")

        # 逐元素比较
        print("\n====== 逐元素相对误差比较 ======")
        print("------ NPU结果 vs 同精度Golden ------")
        error_indices_npu = compare_data(result_flat, golden_same_flat, k, m * n)
        result_info['element_wise_error_count'] = len(error_indices_npu)
        result_info['element_wise_pass'] = len(error_indices_npu) == 0
        
        # MARE/MERE/RMSE 比较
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
        
        # 保存误差值
        result_info['mare_npu'] = mare_npu
        result_info['mere_npu'] = mere_npu
        result_info['rmse_npu'] = rmse_npu
        result_info['mare_upgrade'] = mare_upgrade
        result_info['mere_upgrade'] = mere_upgrade
        result_info['rmse_upgrade'] = rmse_upgrade
        
        # 比较
        print(f"\n------ 开始比较 ------")
        result_info['mare_pass'] = compare_mare(mare_npu, mare_upgrade, dtype)
        result_info['mere_pass'] = compare_mere(mere_npu, mere_upgrade, dtype)
        result_info['rmse_pass'] = compare_rmse(rmse_npu, rmse_upgrade, dtype)
        
        print(f"MARE: {'PASS' if result_info['mare_pass'] else 'FAIL'}")
        print(f"MERE: {'PASS' if result_info['mere_pass'] else 'FAIL'}")
        print(f"RMSE: {'PASS' if result_info['rmse_pass'] else 'FAIL'}")
        
        # 最终判定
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
        description="A5 FP4 Dual Scale Matmul 自动化测试脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 单条测试
  python run_test.py 256 256 128 0 0 0
  
  # CSV批量测试
  python run_test.py --csv test_cases.csv --dtype float
  python run_test.py --csv test_cases.csv --output results.csv
        """
    )
    
    # 位置参数（单条测试模式）
    parser.add_argument('m', type=int, nargs='?', help='矩阵 M 维度')
    parser.add_argument('n', type=int, nargs='?', help='矩阵 N 维度')
    parser.add_argument('k', type=int, nargs='?', help='矩阵 K 维度')
    parser.add_argument('trans_a', type=int, nargs='?', default=0, help='A 是否转置 (0/1)')
    parser.add_argument('trans_b', type=int, nargs='?', default=0, help='B 是否转置 (0/1)')
    parser.add_argument('device_id', type=int, nargs='?', default=0, help='设备 ID')
    
    # CSV 批量测试参数
    parser.add_argument('--csv', type=str, help='CSV 测试用例文件路径')
    parser.add_argument('--dtype', type=str, default="float", help='数据类型 (half/float)')
    parser.add_argument('--output', type=str, default="test_results.csv", 
                        help='测试结果输出 CSV 文件路径')
    
    args = parser.parse_args()
    
    # 判断是否使用 CSV 模式
    if args.csv:
        # CSV 批量测试模式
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
        
        # 如果有失败的用例，返回非零退出码
        failed_count = sum(1 for r in results if r['status'] != 'PASSED')
        if failed_count > 0:
            sys.exit(1)
    
    else:
        # 单条测试模式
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
