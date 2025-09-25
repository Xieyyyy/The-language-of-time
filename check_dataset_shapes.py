#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据集形状检查脚本
检查patched_datasets_32_practical目录中所有.npy文件的形状
"""

import os
import numpy as np
import glob
from pathlib import Path

def check_dataset_shapes(folder_path="patched_datasets_32_practical"):
    """检查数据集文件夹中所有.npy文件的形状"""
    
    if not os.path.exists(folder_path):
        print(f"❌ 目录不存在: {folder_path}")
        return
    
    # 获取所有.npy文件
    npy_files = glob.glob(os.path.join(folder_path, "*.npy"))
    
    if not npy_files:
        print(f"❌ 在 {folder_path} 中未找到.npy文件")
        return
    
    print(f"📊 检查 {folder_path} 中的数据集形状")
    print(f"{'='*80}")
    print(f"{'文件名':<50} {'形状':<25} {'大小(MB)':<10} {'数据类型'}")
    print(f"{'='*80}")
    
    total_files = 0
    total_size_mb = 0
    shapes_summary = {}
    dtypes_summary = {}
    
    # 按文件名排序
    npy_files.sort()
    
    for file_path in npy_files:
        try:
            # 读取numpy数组
            data = np.load(file_path)
            
            # 获取文件信息
            file_name = os.path.basename(file_path)
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            
            # 统计
            total_files += 1
            total_size_mb += file_size_mb
            
            # 形状统计
            shape_key = f"{data.shape}"
            if shape_key in shapes_summary:
                shapes_summary[shape_key] += 1
            else:
                shapes_summary[shape_key] = 1
            
            # 数据类型统计
            dtype_key = str(data.dtype)
            if dtype_key in dtypes_summary:
                dtypes_summary[dtype_key] += 1
            else:
                dtypes_summary[dtype_key] = 1
            
            # 打印文件信息
            print(f"{file_name:<50} {str(data.shape):<25} {file_size_mb:<10.1f} {data.dtype}")
            
            # 释放内存
            del data
            
        except Exception as e:
            print(f"❌ 读取文件失败 {file_path}: {e}")
    
    print(f"{'='*80}")
    print(f"📈 统计摘要:")
    print(f"   总文件数: {total_files}")
    print(f"   总大小: {total_size_mb:.1f}MB ({total_size_mb/1024:.2f}GB)")
    print(f"   平均文件大小: {total_size_mb/total_files:.1f}MB")
    
    print(f"\n📏 形状分布:")
    for shape, count in sorted(shapes_summary.items()):
        print(f"   {shape}: {count} 个文件")
    
    print(f"\n🔢 数据类型分布:")
    for dtype, count in sorted(dtypes_summary.items()):
        print(f"   {dtype}: {count} 个文件")
    
    # 分析窗口大小和特征数
    print(f"\n🔍 详细分析:")
    window_sizes = set()
    feature_counts = {}
    
    for shape_str in shapes_summary.keys():
        # 解析形状字符串，例如 "(9326, 32, 13)"
        try:
            shape_tuple = eval(shape_str)
            if len(shape_tuple) == 3:
                samples, window_size, features = shape_tuple
                window_sizes.add(window_size)
                
                if features in feature_counts:
                    feature_counts[features] += 1
                else:
                    feature_counts[features] = 1
        except:
            pass
    
    if window_sizes:
        print(f"   窗口大小: {sorted(window_sizes)}")
    
    if feature_counts:
        print(f"   特征数分布:")
        for features, count in sorted(feature_counts.items()):
            print(f"     {features} 特征: {count} 个文件")


def main():
    """主函数"""
    print("🔍 数据集形状检查工具")
    print("="*50)
    
    # 检查32窗口的数据集
    check_dataset_shapes("patched_datasets_32_practical")
    
    # 如果存在其他窗口大小，也检查
    other_folders = [
        "patched_datasets_16_practical",
        "patched_datasets_64_practical", 
        "patched_datasets_128_practical",
        "patched_datasets_256_practical"
    ]
    
    for folder in other_folders:
        if os.path.exists(folder):
            print(f"\n" + "="*80)
            check_dataset_shapes(folder)


if __name__ == "__main__":
    main()