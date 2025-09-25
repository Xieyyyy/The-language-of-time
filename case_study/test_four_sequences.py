#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试4个时间序列在同一PDF中的显示
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import os
import pandas as pd
import random

def select_random_sequences_test(num_sequences=4):
    """测试版本：选择4个随机时间序列"""
    data_dir = os.path.join(os.getcwd(), "all_datasets")
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    sequences_data = []
    
    for i in range(num_sequences):
        # 选择随机文件
        random_file = random.choice(csv_files)
        file_path = os.path.join(data_dir, random_file)
        
        # 读取数据
        try:
            data = pd.read_csv(file_path, header=None)
            
            # 选择随机列
            random_col = random.randint(0, min(data.shape[1]-1, 5))  # 限制在前6列
            column_data = data.iloc[:, random_col].dropna().values
            
            # 选择随机起始位置
            if len(column_data) >= 160:  # 确保有足够长度
                start_idx = random.randint(0, len(column_data) - 160)
                sequence = column_data[start_idx:start_idx + 160]
                
                sequences_data.append({
                    'sequence': sequence,
                    'filename': random_file,
                    'start_idx': start_idx,
                    'column_idx': random_col
                })
                print(f"Sequence {i+1}: {random_file}, col={random_col}, start={start_idx}, length={len(sequence)}")
            
        except Exception as e:
            print(f"Error reading {random_file}: {e}")
            continue
    
    return sequences_data

def create_test_plot():
    """创建测试用的4序列图"""
    
    # 设置随机种子
    np.random.seed(42)
    random.seed(42)
    
    # 获取4个随机序列
    sequences_data = select_random_sequences_test(4)
    
    print(f"创建包含{len(sequences_data)}个序列的测试图...")
    
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建PDF
    with PdfPages('test_four_sequences.pdf') as pdf:
        # 创建4行1列的图
        fig, axes = plt.subplots(4, 1, figsize=(16, 20))
        fig.suptitle('Test: Four Random Time Series', fontsize=16, fontweight='bold', y=0.98)
        
        # 绘制每个序列
        for seq_idx in range(4):
            ax = axes[seq_idx]
            
            if seq_idx < len(sequences_data):
                # 有数据的序列
                seq_data = sequences_data[seq_idx]
                sequence = seq_data['sequence']
                filename = seq_data['filename']
                
                # 绘制时间序列
                time_steps = np.arange(len(sequence))
                ax.plot(time_steps, sequence, 'b-', linewidth=2, alpha=0.8)
                
                # 设置标题
                ax.set_title(f'Sequence {seq_idx+1}: {filename} (Col:{seq_data["column_idx"]}, Start:{seq_data["start_idx"]})', 
                            fontsize=12, fontweight='bold')
                
                # 添加网格
                ax.grid(True, alpha=0.3)
                
                # 设置y轴标签
                ax.set_ylabel(f'Value (Seq {seq_idx+1})', fontsize=10)
                
                # 只在最后一个子图显示x轴标签
                if seq_idx == 3:
                    ax.set_xlabel('Time Steps', fontsize=10)
                else:
                    ax.set_xticklabels([])
                    
            else:
                # 空序列
                ax.text(0.5, 0.5, f'No data for sequence {seq_idx+1}', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=14, color='red')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
        
        # 调整布局
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        
        # 保存到PDF
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        print("第一页：4个时间序列已保存到PDF")
        
        # 强制显示
        plt.close(fig)
    
    print("测试PDF已保存: test_four_sequences.pdf")

if __name__ == "__main__":
    create_test_plot()