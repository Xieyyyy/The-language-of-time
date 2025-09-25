#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据集维度重塑脚本

将数据形状从 (样本数, 窗口大小, 特征数) 转换为 (样本数×特征数, 窗口大小)
即将特征维度与样本维度合并
"""

import os
import numpy as np
import glob
from pathlib import Path
import gc
import logging
from tqdm import tqdm

# 配置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def reshape_single_dataset(input_path: str, output_path: str) -> dict:
    """
    重塑单个数据集
    
    参数:
        input_path: 输入文件路径
        output_path: 输出文件路径
        
    返回:
        包含处理信息的字典
    """
    try:
        # 读取原始数据
        logger.info(f"读取文件: {os.path.basename(input_path)}")
        data = np.load(input_path)
        original_shape = data.shape
        
        if len(original_shape) != 3:
            logger.error(f"数据维度错误: {original_shape}, 需要3维数据")
            return {
                'status': 'error',
                'reason': f'Invalid shape: {original_shape}'
            }
        
        samples, window_size, features = original_shape
        
        # 重塑数据: (samples, window_size, features) -> (samples*features, window_size)
        # 方法: 先转置为 (samples, features, window_size)，然后重塑为 (samples*features, window_size)
        reshaped_data = data.transpose(0, 2, 1).reshape(samples * features, window_size)
        
        new_shape = reshaped_data.shape
        logger.info(f"形状转换: {original_shape} -> {new_shape}")
        
        # 保存重塑后的数据
        np.save(output_path, reshaped_data)
        
        # 计算文件大小
        input_size_mb = os.path.getsize(input_path) / (1024 * 1024)
        output_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        
        # 清理内存
        del data, reshaped_data
        gc.collect()
        
        return {
            'status': 'success',
            'original_shape': original_shape,
            'new_shape': new_shape,
            'input_size_mb': input_size_mb,
            'output_size_mb': output_size_mb
        }
        
    except Exception as e:
        logger.error(f"处理文件失败 {input_path}: {e}")
        return {
            'status': 'error',
            'reason': str(e)
        }

def reshape_dataset_folder(input_folder: str, output_folder: str) -> dict:
    """
    重塑整个数据集文件夹
    
    参数:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
        
    返回:
        处理结果统计
    """
    if not os.path.exists(input_folder):
        logger.error(f"输入文件夹不存在: {input_folder}")
        return {}
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取所有.npy文件
    npy_files = glob.glob(os.path.join(input_folder, "*.npy"))
    
    if not npy_files:
        logger.warning(f"在 {input_folder} 中未找到.npy文件")
        return {}
    
    logger.info(f"开始处理 {len(npy_files)} 个文件")
    logger.info(f"输入目录: {input_folder}")
    logger.info(f"输出目录: {output_folder}")
    
    results = {}
    successful = 0
    failed = 0
    total_input_size = 0
    total_output_size = 0
    
    # 处理每个文件
    for input_path in tqdm(npy_files, desc="重塑数据集"):
        file_name = os.path.basename(input_path)
        output_path = os.path.join(output_folder, file_name)
        
        result = reshape_single_dataset(input_path, output_path)
        results[file_name] = result
        
        if result['status'] == 'success':
            successful += 1
            total_input_size += result['input_size_mb']
            total_output_size += result['output_size_mb']
        else:
            failed += 1
    
    logger.info(f"处理完成: 成功 {successful}, 失败 {failed}")
    logger.info(f"总输入大小: {total_input_size:.1f}MB")
    logger.info(f"总输出大小: {total_output_size:.1f}MB")
    
    return results

def reshape_all_window_sizes(window_sizes=None):
    """
    重塑所有窗口大小的数据集
    
    参数:
        window_sizes: 要处理的窗口大小列表
    """
    if window_sizes is None:
        window_sizes = [16, 32, 64, 128, 256]
    
    logger.info(f"开始重塑所有窗口大小: {window_sizes}")
    
    all_results = {}
    
    for window_size in window_sizes:
        input_folder = f"patched_datasets_{window_size}_practical"
        output_folder = f"patched_datasets_{window_size}_reshaped"
        
        logger.info(f"\n{'='*60}")
        logger.info(f"处理窗口大小: {window_size}")
        logger.info(f"{'='*60}")
        
        if not os.path.exists(input_folder):
            logger.warning(f"输入文件夹不存在: {input_folder}")
            continue
        
        results = reshape_dataset_folder(input_folder, output_folder)
        all_results[window_size] = results
        
        # 统计这个窗口大小的结果
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        failed = sum(1 for r in results.values() if r.get('status') == 'error')
        
        if successful > 0:
            total_size = sum(r.get('output_size_mb', 0) for r in results.values() if r.get('status') == 'success')
            logger.info(f"窗口 {window_size}: 成功 {successful}, 失败 {failed}, 输出大小 {total_size:.1f}MB")
        
        # 清理内存
        gc.collect()
    
    return all_results

def print_reshape_summary(all_results):
    """打印重塑结果摘要"""
    logger.info(f"\n{'='*80}")
    logger.info("数据重塑结果摘要:")
    logger.info(f"{'='*80}")
    
    total_files = 0
    total_size = 0
    
    print(f"{'窗口大小':<8} {'成功文件':<8} {'失败文件':<8} {'输出大小(MB)':<12} {'示例转换'}")
    print("-" * 80)
    
    for window_size, results in all_results.items():
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        failed = sum(1 for r in results.values() if r.get('status') == 'error')
        size_mb = sum(r.get('output_size_mb', 0) for r in results.values() if r.get('status') == 'success')
        
        total_files += successful
        total_size += size_mb
        
        # 找一个示例转换
        example = ""
        for result in results.values():
            if result.get('status') == 'success':
                orig = result['original_shape']
                new = result['new_shape']
                example = f"{orig} -> {new}"
                break
        
        print(f"{window_size:<8} {successful:<8} {failed:<8} {size_mb:<12.1f} {example}")
    
    print("-" * 80)
    print(f"{'总计':<8} {total_files:<8} {'-':<8} {total_size:<12.1f} ({total_size/1024:.2f}GB)")
    
    logger.info(f"\n重塑完成！")
    logger.info(f"总计处理 {total_files} 个文件")
    logger.info(f"总输出大小: {total_size:.1f}MB ({total_size/1024:.2f}GB)")

def main():
    """主函数"""
    logger.info("🔄 开始数据集维度重塑...")
    
    try:
        # 重塑所有窗口大小
        all_results = reshape_all_window_sizes([16, 32, 64, 128, 256])
        
        # 打印摘要
        print_reshape_summary(all_results)
        
        logger.info("✅ 数据重塑任务完成！")
        
    except Exception as e:
        logger.error(f"程序异常: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())