#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
检查重塑后数据集形状脚本
查看patched_datasets_32_reshaped目录中所有.npy文件的形状
"""

import os
import numpy as np
import glob
from pathlib import Path

def check_reshaped_dataset_shapes(folder_path="patched_datasets_32_reshaped"):
    """检查重塑后数据集文件夹中所有.npy文件的形状"""
    
    if not os.path.exists(folder_path):
        print(f"❌ 目录不存在: {folder_path}")
        return
    
    # 获取所有.npy文件
    npy_files = glob.glob(os.path.join(folder_path, "*.npy"))
    
    if not npy_files:
        print(f"❌ 在 {folder_path} 中未找到.npy文件")
        return
    
    print(f"📊 检查 {folder_path} 中的重塑后数据集形状")
    print(f"{'='*90}")
    print(f"{'文件名':<50} {'形状':<20} {'大小(MB)':<10} {'数据类型':<8} {'样本数'}")
    print(f"{'='*90}")
    
    total_files = 0
    total_size_mb = 0
    total_samples = 0
    window_size = None
    
    # 按文件名排序
    npy_files.sort()
    
    for file_path in npy_files:
        try:
            # 读取numpy数组
            data = np.load(file_path)
            
            # 获取文件信息
            file_name = os.path.basename(file_path)
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            shape = data.shape
            
            # 统计
            total_files += 1
            total_size_mb += file_size_mb
            
            if len(shape) == 2:
                samples, window = shape
                total_samples += samples
                if window_size is None:
                    window_size = window
            else:
                samples = "N/A"
                window = "N/A"
            
            # 打印文件信息
            print(f"{file_name:<50} {str(shape):<20} {file_size_mb:<10.1f} {str(data.dtype):<8} {samples}")
            
            # 释放内存
            del data
            
        except Exception as e:
            print(f"❌ 读取文件失败 {file_path}: {e}")
    
    print(f"{'='*90}")
    print(f"📈 统计摘要:")
    print(f"   总文件数: {total_files}")
    print(f"   总大小: {total_size_mb:.1f}MB ({total_size_mb/1024:.2f}GB)")
    print(f"   平均文件大小: {total_size_mb/total_files:.1f}MB")
    print(f"   窗口大小: {window_size}")
    print(f"   总样本数: {total_samples:,}")
    print(f"   平均每文件样本数: {total_samples//total_files:,}")

def main():
    """主函数"""
    print("🔍 重塑后数据集形状检查工具")
    print("="*50)
    
    # 检查32窗口的重塑数据集
    check_reshaped_dataset_shapes("patched_datasets_32_reshaped")

if __name__ == "__main__":
    main()