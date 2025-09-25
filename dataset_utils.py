#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
时间序列数据集工具模块

这个模块提供了一组用于读取和管理'all_datasets'文件夹中CSV文件的实用功能。主要功能包括：
- 批量读取所有CSV文件到内存
- 读取特定CSV文件并自动检测编码
- 列出所有CSV文件的详细信息（列数、行数、大小等）
- 预览特定CSV文件的数据内容和统计信息
- （可选）合并所有结构相同的CSV文件为一个大文件
"""

import os  # 操作系统接口，用于文件和目录操作
import pandas as pd  # 数据处理库，用于读取和操作CSV文件
import glob  # 文件通配符匹配，用于查找CSV文件
import logging  # 日志记录模块

# Setup logging
# 配置日志系统
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def read_csv_files_from_datasets(datasets_folder = "all_datasets"):
    """
    从指定文件夹批量读取所有CSV文件并存储到字典中
    
    这个函数会扫描指定文件夹中的所有CSV文件，并将它们加载到内存中。
    每个文件都会被读取为pandas DataFrame，并以文件名（不含扩展名）作为键存储。
    
    参数：
        datasets_folder (str): 包含CSV文件的文件夹路径，默认为"all_datasets"
    
    返回：
        dict: 一个字典，键为文件名（不含扩展名），值为对应的pandas DataFrame
              如果文件夹不存在或没有CSV文件，则返回空字典
    
    功能说明：
        - 首先检查文件夹是否存在
        - 使用glob模式匹配查找所有.csv文件
        - 逐个读取CSV文件并处理可能的异常
        - 记录每个文件的读取状态和基本信息
    """
    # 检查文件夹是否存在，如果不存在则记录错误并返回空字典
    if not os.path.exists(datasets_folder):
        logger.error(f"Folder '{datasets_folder}' does not exist")
        return {}

    # 使用glob模式匹配查找所有CSV文件
    csv_files = glob.glob(os.path.join(datasets_folder, "*.csv"))
    if not csv_files:
        logger.warning(f"No CSV files found in folder '{datasets_folder}'")
        return {}

    # 初始化存储数据的字典
    loaded_data = {}
    logger.info(f"Found {len(csv_files)} CSV files:")

    # 遍历所有CSV文件并逐个读取
    for file_path in csv_files:
        try:
            # 提取文件名（不含扩展名）作为字典的键
            file_name = os.path.splitext(os.path.basename(file_path))[0]
            # 使用pandas读取CSV文件
            data = pd.read_csv(file_path)
            # 将读取的数据存入字典
            loaded_data[file_name] = data
            # 记录成功读取的信息，包括数据形状和列名
            logger.info(f"✓ Successfully read: {file_name}.csv - Shape: {data.shape}, Columns: {list(data.columns)}")
        except Exception as e:
            # 捕获并记录读取过程中的任何异常
            logger.error(f"✗ Error reading file {file_path}: {str(e)}")

    return loaded_data


def read_specific_csv_file(filename, datasets_folder="all_datasets", **kwargs):
    """
    从指定文件夹读取特定CSV文件并自动检测编码
    
    这个函数自动处理UTF-8和GBK编码，确保能够正确读取各种编码格式的CSV文件。
    当UTF-8编码失败时，会自动尝试GBK编码。
    
    参数：
        filename：CSV文件名（可带或不带.csv扩展名）
        datasets_folder：包含CSV文件的文件夹路径，默认为"all_datasets"
        **kwargs：传递给pandas.read_csv的其他关键字参数，如sep=','等
    
    返回：
        pandas.DataFrame：读取的数据，如果文件不存在或读取失败则返回None
    
    编码处理逻辑：
        1. 首先尝试UTF-8编码（最常用的编码格式）
        2. 如果UTF-8失败，尝试GBK编码（中文环境中常见的编码格式）
        3. 如果都失败，记录错误并返回None
    """
    # 如果文件名没有.csv扩展名，自动添加
    if not filename.endswith('.csv'):
        filename += '.csv'
    # 构建完整的文件路径
    file_path = os.path.join(datasets_folder, filename)

    try:
        # 检查文件是否存在
        if os.path.exists(file_path):
            # 首先尝试用UTF-8编码读取
            data = pd.read_csv(file_path, encoding='utf-8', **kwargs)
            logger.info(f"Successfully read {filename} - Shape: {data.shape}, Columns: {list(data.columns)}")
            return data
        else:
            logger.warning(f"File {filename} does not exist")
            return None
    except UnicodeDecodeError:
        # UTF-8编码失败，尝试GBK编码
        logger.warning(f"UTF-8 encoding error, trying GBK encoding to read {filename}...")
        try:
            data = pd.read_csv(file_path, encoding='gbk', **kwargs)
            logger.info(f"Successfully read {filename} with GBK encoding - Shape: {data.shape}")
            return data
        except Exception as e:
            # GBK编码也失败，记录错误
            logger.error(f"Error reading file {filename} with GBK encoding: {str(e)}")
            return None
    except Exception as e:
        # 捕获其他类型的异常（如文件格式错误等）
        logger.error(f"Unknown error reading file {filename}: {str(e)}")
        return None


def list_csv_files(datasets_folder="all_datasets"):
    """
    列出指定文件夹中所有CSV文件的详细信息
    
    该函数提供每个CSV文件的完整信息，包括：
    - 列数：数据集中的特征数量
    - 行数：数据集中的样本数量
    - 文件大小：以KB为单位的文件大小
    - 列名：所有列的名称列表
    
    这些信息有助于了解数据集的基本特征和数据规模。
    
    参数：
        datasets_folder：包含CSV文件的文件夹路径，默认为"all_datasets"
    
    返回：
        list：文件夹中找到的文件名列表
    
    性能优化说明：
        - 使用nrows=0只读取列名，避免加载整个文件到内存
        - 使用文件流逐行计数来获取行数，避免内存消耗过大
        - 快速获取文件大小信息
    """
    # 检查文件夹是否存在
    if not os.path.exists(datasets_folder):
        logger.error(f"Folder '{datasets_folder}' does not exist")
        return []

    # 查找所有CSV文件
    csv_files = glob.glob(os.path.join(datasets_folder, "*.csv"))
    # 提取文件名（不含路径）
    file_names = [os.path.basename(f) for f in csv_files]

    if file_names:
        logger.info("CSV files information in all_datasets folder:")
        # 遍历每个文件，获取详细信息
        for i, filename in enumerate(file_names, 1):
            file_path = os.path.join(datasets_folder, filename)
            try:
                # 快速获取列信息：只读取列名，不加载整个文件（节省内存）
                data_preview = pd.read_csv(file_path, nrows=0)  # Read only column names
                # 获取文件大小（KB）
                file_size_kb = os.path.getsize(file_path) / 1024
                # 快速计算行数：使用文件流逐行计数（避免内存消耗过大）
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    row_count = sum(1 for _ in f) - 1  # 减去表头行

                # 打印文件详细信息
                print(f"{i}. {filename}")
                print(f"   - Columns: {len(data_preview.columns)}, Rows: {row_count}")
                print(f"   - File size: {file_size_kb:.1f} KB")
                print(f"   - Column names: {list(data_preview.columns)}")
            except Exception as e:
                # 处理文件读取异常
                logger.error(f"{i}. {filename} - Unable to read file information: {str(e)}")
    else:
        logger.warning("No CSV files found")
    return file_names


def preview_csv_data(filename, rows=5, datasets_folder="all_datasets"):
    """
    预览特定CSV文件的前几行数据和基本统计信息
    
    这个函数提供了一种快速查看CSV文件内容的方式，包括：
    - 数据的前几行内容
    - 每列的数据类型
    - 基本统计信息（计数、均值、标准差、最小值、最大值等）
    
    参数：
        filename：CSV文件名（可带或不带.csv扩展名）
        rows：要显示的行数，默认为5行
        datasets_folder：包含CSV文件的文件夹路径，默认为"all_datasets"
    
    输出信息说明：
        - 数据预览：显示前rows行的实际数据内容
        - 数据类型：显示每列的数据类型（int64, float64, object等）
        - 统计信息：包括count（非空值数量）、mean（均值）、std（标准差）、
                    min（最小值）、25%（第一四分位数）、50%（中位数）、
                    75%（第三四分位数）、max（最大值）
    """
    # 调用read_specific_csv_file函数读取数据
    data = read_specific_csv_file(filename, datasets_folder)
    if data is not None:
        # 打印数据预览
        print(f"\n=== Preview of first {rows} rows of {filename} ===")
        print(data.head(rows))
        # 打印数据类型信息
        print("\nData types:")
        print(data.dtypes)
        # 打印基本统计信息
        print("\nBasic statistics:")
        print(data.describe())


def combine_csv_files(output_filename="combined_data.csv", 
                      datasets_folder="all_datasets"):
    """
    将指定文件夹中的所有CSV文件合并为一个文件
    
    这个函数将所有CSV文件合并成一个大文件，要求所有CSV文件具有完全相同的列结构。
    如果列结构不一致，合并操作将失败。
    
    合并策略：
    - 使用pandas.concat按行合并所有数据
    - 重置索引以确保索引连续性
    - 保存为UTF-8编码的CSV文件
    
    注意事项：
    - 所有CSV文件必须具有相同的列名和列顺序
    - 合并后的文件可能会很大，确保有足够的磁盘空间
    - 合并操作会加载所有文件到内存中，对于大文件可能内存不足
    
    参数：
        output_filename：输出合并CSV文件的名称，默认为"combined_data.csv"
        datasets_folder：包含CSV文件的文件夹路径，默认为"all_datasets"
    
    返回：
        pandas.DataFrame：合并后的DataFrame，如果合并失败则返回None
    
    异常处理：
        - 捕获合并过程中的各种异常
        - 提供详细的错误信息，帮助诊断列结构不一致等问题
    """
    # 首先读取所有CSV文件
    all_data = read_csv_files_from_datasets(datasets_folder)
    if not all_data:
        logger.warning("No CSV files found to combine")
        return None

    try:
        # 使用pandas.concat按行合并所有DataFrame
        # ignore_index=True表示重置索引，避免索引冲突
        combined_df = pd.concat(all_data.values(), ignore_index=True)
        # 构建输出文件路径
        output_path = os.path.join(datasets_folder, output_filename)
        # 保存合并后的数据为CSV文件
        # index=False表示不保存索引列
        # encoding='utf-8'确保使用UTF-8编码保存
        combined_df.to_csv(output_path, index=False, encoding='utf-8')
        # 记录成功信息
        logger.info(f"Successfully combined {len(all_data)} files into {output_filename}")
        logger.info(f"Combined data shape: {combined_df.shape}")
        return combined_df
    except Exception as e:
        # 捕获并记录合并过程中的异常
        logger.error(f"Error combining files: {str(e)}")
        logger.error("The error might be due to inconsistent column names or counts across files.")
        return None


def main():
    """
    演示数据集工具用法的示例主函数
    
    这个函数展示了如何使用本模块中的各种功能：
    1. 批量读取所有CSV文件
    2. 列出所有CSV文件的详细信息
    3. 读取特定文件
    4. 预览数据内容
    5. 显示已加载数据的基本信息
    
    可以作为使用本模块的参考示例。
    """
    print("=== Example 1: Reading all CSV files ===")
    # 示例1：批量读取所有CSV文件
    all_data = read_csv_files_from_datasets()

    print("\n=== Example 2: Listing all CSV file information ===")
    # 示例2：列出所有CSV文件的详细信息
    file_list = list_csv_files()

    if file_list:
        # 如果存在CSV文件，选择第一个文件进行后续操作演示
        first_file = file_list[0]
        
        print(f"\n=== Example 3: Reading specific file '{first_file}' ===")
        # 示例3：读取特定文件
        _ = read_specific_csv_file(first_file)

        print(f"\n=== Example 4: Previewing data from file '{first_file}' ===")
        # 示例4：预览数据内容
        preview_csv_data(first_file, rows=5)

    print("\n=== Accessing loaded data ===")
    # 显示已加载数据的基本信息
    if all_data:
        for name, data in all_data.items():
            print(f"Loaded dataset '{name}': Shape {data.shape}")
    else:
        print("No data loaded.")


if __name__ == "__main__":
    # 当作为主程序运行时，执行main()函数
    main()