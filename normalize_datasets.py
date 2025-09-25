import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import time
from pathlib import Path

def normalize_csv_file(input_file, output_folder):
    """
    对单个CSV文件进行标准化处理：
    1. 去除时间相关列和表头
    2. 对每一列进行min-max标准化
    3. 使用原文件名保存到指定文件夹
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(input_file)
        
        if df.empty:
            print(f"⚠️  警告: {input_file} 为空文件，跳过处理")
            return False
        
        # 获取原文件名（不含扩展名）
        original_filename = Path(input_file).stem
        
        # 1. 去除时间相关列
        # 常见的时间列名
        time_columns = ['date', 'time', 'timestamp', 'datetime', 'observation_date', 'Time']
        
        # 找到实际存在的时间列
        time_cols_found = [col for col in time_columns if col in df.columns]
        
        if time_cols_found:
            # 去除时间列
            df_data = df.drop(columns=time_cols_found)
            print(f"📅 已去除时间列: {time_cols_found}")
        else:
            # 如果没有找到常见时间列，假设第一列是时间列
            if len(df.columns) > 1:
                df_data = df.iloc[:, 1:]  # 去除第一列
                print(f"📅 假设第一列是时间列，已去除: {df.columns[0]}")
            else:
                print(f"⚠️ 警告: {input_file} 只有一列且不是时间列，跳过处理")
                return False
        
        # 检查是否还有数据
        if df_data.empty:
            print(f"⚠️ 警告: {input_file} 去除时间列后无数据，跳过处理")
            return False
        
        # 2. 对每一列进行min-max标准化
        # Min-Max标准化: (x - min) / (max - min)
        normalized_data = df_data.copy()
        
        for column in df_data.columns:
            col_data = df_data[column]
            
            # 删除全为常数的列
            if col_data.nunique() <= 1:
                print(f"🗑️ 删除常数列: {column} (所有值相同)")
                normalized_data = normalized_data.drop(columns=[column])
                continue
            
            # Min-Max标准化
            min_val = col_data.min()
            max_val = col_data.max()
            
            if max_val == min_val:
                normalized_data[column] = 0.0
            else:
                normalized_data[column] = (col_data - min_val) / (max_val - min_val)
        
        # 3. 使用原文件名保存处理后的数据集
        output_file = os.path.join(output_folder, f"{original_filename}.csv")
        
        # 保存为CSV，不包含索引和表头
        normalized_data.to_csv(output_file, index=False, header=False, float_format='%.6f')
        
        return True
        
    except Exception as e:
        print(f"❌ 处理 {input_file} 时出错: {str(e)}")
        return False

def process_all_datasets(input_folder, output_folder):
    """
    处理文件夹中的所有CSV文件
    """
    # 确保输入文件夹存在
    if not os.path.exists(input_folder):
        print(f"❌ 错误: 输入文件夹不存在: {input_folder}")
        return
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    print(f"📁 输出文件夹: {output_folder}")
    
    # 获取所有CSV文件
    csv_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"❌ 错误: 在 {input_folder} 中没有找到CSV文件")
        return
    
    print(f"🔍 找到 {len(csv_files)} 个CSV文件")
    
    # 统计信息
    successful = 0
    failed = 0
    processing_times = []
    
    # 使用tqdm显示进度条
    print("\n🚀 开始处理CSV文件...")
    for csv_file in tqdm(csv_files, desc="处理进度", ncols=100):
        input_file = os.path.join(input_folder, csv_file)
        
        start_time = time.time()
        success = normalize_csv_file(input_file, output_folder)
        end_time = time.time()
        
        processing_time = end_time - start_time
        processing_times.append(processing_time)
        
        if success:
            successful += 1
            print(f"✅ 成功处理: {csv_file} (耗时: {processing_time:.2f}秒)")
        else:
            failed += 1
            print(f"❌ 处理失败: {csv_file}")
    
    # 打印处理结果统计
    print(f"\n📊 处理结果统计:")
    print(f"   ✅ 成功处理: {successful} 个文件")
    print(f"   ❌ 处理失败: {failed} 个文件")
    print(f"   📈 总处理时间: {sum(processing_times):.2f} 秒")
    print(f"   ⏱️  平均处理时间: {np.mean(processing_times):.2f} 秒/文件")
    
    if successful > 0:
        print(f"   📁 标准化后的文件保存在: {output_folder}")
    
    return successful, failed

def main():
    """主函数"""
    # 设置文件夹路径
    # 获取当前脚本所在目录（根目录）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    input_folder = os.path.join(current_dir, "all_datasets")
    output_folder = os.path.join(current_dir, "normalized")
    
    print("🎯 CSV文件标准化处理程序")
    print("=" * 50)
    print(f"📂 输入文件夹: {input_folder}")
    print(f"📂 输出文件夹: {output_folder}")
    print("=" * 50)
    
    # 处理所有数据集
    successful, failed = process_all_datasets(input_folder, output_folder)
    
    print("\n" + "=" * 50)
    print("🏁 程序执行完成")
    
    if successful > 0:
        print(f"🎉 成功处理了 {successful} 个文件！")
    if failed > 0:
        print(f"⚠️  有 {failed} 个文件处理失败，请检查错误信息")

if __name__ == "__main__":
    main()