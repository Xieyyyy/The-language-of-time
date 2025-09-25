#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
平衡优化的时间序列数据分块处理脚本

基于文件大小的智能分级处理策略：
- 小文件 (< 50MB): 小块流式处理
- 中等文件 (50MB - 200MB): 中块流式处理 
- 大文件 (200MB - 500MB): 大块流式处理
- 超大文件 (> 500MB): 极小块流式处理

核心平衡策略：
- 内存友好：保留足够内存给系统和其他进程（70%警告，80%严重）
- 动态监控：实时调整处理参数保证系统稳定
- 临时文件缓存：避免内存峰值影响系统性能
- 适度批处理：在效率和稳定性之间找到平衡点
"""

import os
import glob
import numpy as np
import pandas as pd
import warnings
import gc
import logging
import psutil
import tempfile
import shutil
import time
from typing import Tuple, Optional, List, Iterator, Generator
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import concurrent.futures

# 配置日志系统
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# MPS GPU加速支持
try:
    import torch
    MPS_AVAILABLE = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
    if MPS_AVAILABLE:
        MPS_DEVICE = torch.device("mps")
        logger.info("检测到MPS GPU加速支持")
    else:
        logger.info("MPS不可用")
except ImportError:
    MPS_AVAILABLE = False
    logger.info("未安装PyTorch，无法使用MPS加速")

# 全局处理函数 - 用于多进程
def process_single_file_worker(args):
    """全局单个文件处理函数 - 用于多进程并行"""
    file_path, input_folder, window_size, step_size, skip_files = args
    try:
        # 在子进程中创建新的处理器实例
        processor = UltraOptimizedDatasetProcessor(
            input_folder=input_folder,
            window_size=window_size,
            step_size=step_size,
            skip_files=skip_files
        )
        result = processor.process_file(file_path)
        processor.force_cleanup()
        return result
    except Exception as e:
        file_name = os.path.basename(file_path)
        return {'file_name': file_name, 'status': 'error', 'error': str(e)}

# 忽略警告
warnings.filterwarnings('ignore')


class UltraOptimizedDatasetProcessor:
    """
    平衡优化的数据集处理器
    
    根据文件大小智能选择处理策略，在处理效率和系统稳定性之间找到最佳平衡点。
    确保为系统和其他进程保留足够的内存资源。
    """
    
    # 文件大小阈值定义（MB）- 极致性能优化
    SMALL_FILE_THRESHOLD = 50   # < 50MB: 小块处理
    MEDIUM_FILE_THRESHOLD = 200  # 50MB - 200MB: 中块处理  
    LARGE_FILE_THRESHOLD = 500   # 200MB - 500MB: 大块处理
    # > 500MB 为超大文件，使用特殊处理
    
    # 平衡内存使用阈值 - 保证系统和其他进程正常运行
    MEMORY_WARNING_THRESHOLD = 70.0  # 内存使用超过70%时警告
    MEMORY_CRITICAL_THRESHOLD = 80.0  # 内存使用超过80%时暂停
    
    # 极致块大小配置 - 压榨本机内存
    CHUNK_SIZE_SMALL = 500000   # 小文件块大小 - 5倍提升
    CHUNK_SIZE_MEDIUM = 400000   # 中等文件块大小 - 5倍提升
    CHUNK_SIZE_LARGE = 300000    # 大文件块大小 - 5倍提升
    CHUNK_SIZE_ULTRA = 200000    # 超大文件块大小 - 4倍提升
    
    def __init__(self, input_folder: str = 'all_datasets', window_size: int = 16, 
                 step_size: int = 1, temp_dir: Optional[str] = None, skip_files: list = None):
        """
        初始化处理器 - 平衡优化版本
        
        参数:
            input_folder: 输入文件夹
            window_size: 滑动窗口大小
            step_size: 滑动步长
            temp_dir: 临时文件目录
            skip_files: 需要跳过的文件列表
        """
        self.input_folder = input_folder
        self.window_size = window_size
        self.step_size = step_size
        self.output_folder = f'patched_datasets_{window_size}'
        self.skip_files = skip_files or ['kaggle_web_traffic_dataset_without_missing_values.csv']
        
        # 初始化时检查内存状态
        initial_memory = self.get_memory_usage() if hasattr(self, 'get_memory_usage') else psutil.virtual_memory().percent
        logger.info(f"初始化内存使用率: {initial_memory:.1f}%")
        
        # 创建输出文件夹
        os.makedirs(self.output_folder, exist_ok=True)
        
        # 创建临时目录
        if temp_dir is None:
            self.temp_dir = tempfile.mkdtemp(prefix=f'ultra_opt_{window_size}_')
        else:
            self.temp_dir = temp_dir
            os.makedirs(self.temp_dir, exist_ok=True)
        
        # 检查磁盘空间
        disk_usage = shutil.disk_usage(self.temp_dir)
        free_space_gb = disk_usage.free / (1024**3)
        if free_space_gb < 5:  # 少于5GB时警告
            logger.warning(f"临时目录可用空间不足: {free_space_gb:.1f}GB")
            
        # 初始化MPS加速
        self.use_mps = MPS_AVAILABLE
        if self.use_mps:
            logger.info("启用MPS GPU加速")
        
        # 多进程配置 - 压榨CPU性能
        self.num_processes = min(cpu_count(), 8)  # 最多8个进稏避免内存压力过大
        logger.info(f"启用{self.num_processes}个并行进稏")
        
        logger.info(f"平衡优化处理器初始化完成 - 窗口大小: {window_size}, 临时目录: {self.temp_dir}")
        logger.info(f"内存配置 - 警告阈值: {self.MEMORY_WARNING_THRESHOLD}%, 严重阈值: {self.MEMORY_CRITICAL_THRESHOLD}%")
    
    def force_cleanup(self):
        """强制清理内存和临时文件"""
        # 清理临时目录
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            try:
                # 先尝试清理所有临时文件
                for root, dirs, files in os.walk(self.temp_dir):
                    for file in files:
                        try:
                            os.remove(os.path.join(root, file))
                        except:
                            pass
                
                shutil.rmtree(self.temp_dir, ignore_errors=True)
                logger.info(f"强制清理临时目录: {self.temp_dir}")
            except Exception as e:
                logger.warning(f"强制清理临时目录失败: {e}")
        
        # 强制垃圾回收
        gc.collect()
        
        # 检查内存状态
        memory_usage = self.get_memory_usage()
        logger.info(f"清理后内存使用率: {memory_usage:.1f}%")
    
    def mps_accelerated_vstack(self, arrays: List[np.ndarray]) -> np.ndarray:
        """使用MPS GPU加速的垂直堆叠"""
        if not self.use_mps or len(arrays) < 2:
            return np.vstack(arrays)
        
        try:
            # 转换到MPS设备
            torch_arrays = [torch.from_numpy(arr).to(MPS_DEVICE) for arr in arrays]
            # GPU加速堆叠
            result_torch = torch.vstack(torch_arrays)
            # 转回numpy
            result = result_torch.cpu().numpy()
            
            # 清理GPU内存
            del torch_arrays, result_torch
            if hasattr(torch.mps, 'empty_cache'):
                torch.mps.empty_cache()
            
            return result
        except Exception as e:
            logger.warning(f"MPS加速失败，回退到CPU: {e}")
            return np.vstack(arrays)
    
    def mps_accelerated_operations(self, data: np.ndarray) -> np.ndarray:
        """使用MPS进行数据处理加速"""
        if not self.use_mps or data.size < 100000:  # 小数据集不使用GPU
            return data
        
        try:
            # 转换到MPS
            torch_data = torch.from_numpy(data).to(MPS_DEVICE)
            
            # GPU上的数据处理（如果需要）
            # 这里可以添加更多GPU加速的操作
            
            # 转回numpy
            result = torch_data.cpu().numpy()
            
            # 清理GPU内存
            del torch_data
            if hasattr(torch.mps, 'empty_cache'):
                torch.mps.empty_cache()
            
            return result
        except Exception as e:
            logger.warning(f"MPS数据处理失败，使用CPU: {e}")
            return data
    
    def __del__(self):
        """清理临时目录"""
        self.force_cleanup()
    
    def get_memory_usage(self) -> float:
        """获取当前内存使用百分比"""
        return psutil.virtual_memory().percent
    
    def get_available_memory_mb(self) -> float:
        """获取可用内存（MB）"""
        return psutil.virtual_memory().available / (1024 * 1024)
    
    def wait_for_memory_available(self, required_memory_mb: float = 500.0, max_wait_time: int = 60):
        """等待足够内存可用"""
        start_time = time.time()
        while time.time() - start_time < max_wait_time:
            memory_usage = self.get_memory_usage()
            available_memory = self.get_available_memory_mb()
            
            if memory_usage < self.MEMORY_CRITICAL_THRESHOLD and available_memory > required_memory_mb:
                return
            
            logger.warning(f"内存使用率较高，等待释放... 使用率: {memory_usage:.1f}%, 可用: {available_memory:.1f}MB")
            gc.collect()  # 强制垃圾回收
            time.sleep(3)  # 增加等待时间，减少频繁检查
        
        logger.error(f"等待内存超时 ({max_wait_time}s)，强制继续执行")
    
    def get_optimal_chunk_size(self, file_size_mb: float, file_class: str) -> int:
        """根据文件大小和内存状况动态确定最优块大小"""
        available_memory = self.get_available_memory_mb()
        memory_usage = self.get_memory_usage()
        
        # 基础块大小
        if file_class == "small":
            base_chunk = self.CHUNK_SIZE_SMALL
        elif file_class == "medium":
            base_chunk = self.CHUNK_SIZE_MEDIUM
        elif file_class == "large":
            base_chunk = self.CHUNK_SIZE_LARGE
        else:  # ultra
            base_chunk = self.CHUNK_SIZE_ULTRA
        
        # 平衡内存利用 - 保证系统稳定运行
        if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:
            base_chunk = max(30000, int(base_chunk * 0.5))  # 显著减少块大小
        elif memory_usage > self.MEMORY_WARNING_THRESHOLD:
            base_chunk = max(50000, int(base_chunk * 0.7))  # 适度减少块大小
        elif available_memory > 3000:  # 大于3GB可用内存时适度增加
            base_chunk = min(800000, int(base_chunk * 1.5))  # 适度增加块大小
        
        return base_chunk
    
    def classify_file(self, file_path: str) -> Tuple[str, float]:
        """
        根据文件大小对文件进行分类
        
        返回:
            (分类, 文件大小MB)
        """
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        
        if file_size_mb < self.SMALL_FILE_THRESHOLD:
            return "small", file_size_mb
        elif file_size_mb < self.MEDIUM_FILE_THRESHOLD:
            return "medium", file_size_mb
        elif file_size_mb < self.LARGE_FILE_THRESHOLD:
            return "large", file_size_mb
        else:
            return "ultra", file_size_mb
    
    def should_skip_file(self, file_path: str) -> bool:
        """
        检查是否应该跳过该文件
        
        参数:
            file_path: 文件路径
        
        返回:
            True如果应该跳过，False否则
        """
        file_name = os.path.basename(file_path)
        
        # 检查是否在跳过列表中
        for skip_pattern in self.skip_files:
            if skip_pattern in file_path or skip_pattern in file_name:
                return True
        return False
    
    def estimate_memory_requirement(self, file_size_mb: float, num_features: int) -> float:
        """
        估算处理所需的内存（MB）
        
        参数:
            file_size_mb: 文件大小MB
            num_features: 特征数量
        
        返回:
            预估内存需求MB
        """
        # 估算公式：文件大小 * 窗口大小 * 特征数 * 处理倍数 * float32字节数
        processing_multiplier = 3  # 考虑中间数据的倍数
        return file_size_mb * self.window_size * num_features * processing_multiplier * 4 / (1024 * 1024)
    
    def detect_csv_format(self, file_path: str) -> Tuple[bool, int]:
        """检测CSV格式和特征数量"""
        try:
            # 先检查文件名或路径，normalized目录下的文件都没有表头
            if 'normalized' in file_path:
                # normalized目录下的文件都是纯数值，没有表头
                sample = pd.read_csv(file_path, nrows=10, header=None)
                has_header = False
                num_features = sample.shape[1]
            else:
                # 读取少量行来检测格式
                sample = pd.read_csv(file_path, nrows=10, header=None)  # 先尝试无表头读取
                
                # 检查第一行是否为字符串（可能是表头）
                first_row_is_text = False
                try:
                    # 尝试将第一行转换为数值
                    pd.to_numeric(sample.iloc[0], errors='raise')
                except:
                    first_row_is_text = True
                
                if first_row_is_text:
                    # 重新读取，跳过表头
                    sample = pd.read_csv(file_path, nrows=10, header=0)
                    has_header = True
                    # 只保留数值列
                    numeric_cols = sample.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        num_features = len(numeric_cols)
                    else:
                        # 尝试转换所有列
                        try:
                            test_data = sample.apply(pd.to_numeric, errors='coerce')
                            num_features = test_data.dropna(axis=1).shape[1]
                        except:
                            num_features = sample.shape[1]
                else:
                    # 没有表头，所有列都是数据
                    has_header = False
                    num_features = sample.shape[1]
            
            del sample
            gc.collect()
            
            return has_header, num_features
            
        except Exception as e:
            logger.error(f"检测CSV格式失败 {file_path}: {e}")
            raise
    
    def stream_csv_data(self, file_path: str, chunk_size: int, has_header: bool) -> Iterator[np.ndarray]:
        """
        流式读取CSV数据生成器
        
        参数:
            file_path: CSV文件路径
            chunk_size: 每块大小
            has_header: 是否有表头
        
        产出:
            数据块生成器
        """
        try:
            if has_header:
                chunk_reader = pd.read_csv(
                    file_path, 
                    chunksize=chunk_size,
                    header=0,
                    na_values=['', ' ', 'NULL', 'null', 'NaN', 'nan'],
                    keep_default_na=True
                )
            else:
                chunk_reader = pd.read_csv(
                    file_path, 
                    chunksize=chunk_size,
                    header=None,
                    na_values=['', ' ', 'NULL', 'null', 'NaN', 'nan'],
                    keep_default_na=True
                )
            
            for chunk_idx, chunk in enumerate(chunk_reader):
                try:
                    # 内存检查
                    if self.get_memory_usage() > self.MEMORY_WARNING_THRESHOLD:
                        self.wait_for_memory_available(required_memory_mb=100.0, max_wait_time=15)
                    
                    if has_header:
                        # 只保留数值列
                        numeric_cols = chunk.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            chunk = chunk[numeric_cols]
                        else:
                            # 尝试转换所有列
                            chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    else:
                        # 没有表头，直接转换为数值
                        chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    
                    # 处理缺失值
                    chunk = chunk.fillna(0.0)
                    
                    # 检查数据是否为空
                    if chunk.empty or chunk.shape[0] == 0:
                        logger.warning(f"第 {chunk_idx} 块数据为空，跳过")
                        continue
                    
                    # 使用float32保证精度和性能平衡
                    data_chunk = chunk.values.astype(np.float32)
                    
                    # 检查数据有效性
                    if data_chunk.size == 0:
                        logger.warning(f"第 {chunk_idx} 块为空，跳过")
                        continue
                    
                    # 检查数据形状
                    if len(data_chunk.shape) != 2:
                        logger.warning(f"第 {chunk_idx} 块数据形状异常: {data_chunk.shape}")
                        continue
                    
                    yield data_chunk
                    
                except Exception as e:
                    logger.error(f"处理第 {chunk_idx} 块时出错: {e}")
                    continue
                finally:
                    # 立即清理块内存
                    del chunk
                    if chunk_idx % 50 == 0:  # 每50块进行一次垃圾回收
                        gc.collect()
            
        except Exception as e:
            logger.error(f"流式读取CSV失败 {file_path}: {e}")
            raise
        finally:
            try:
                chunk_reader.close() if hasattr(chunk_reader, 'close') else None
            except:
                pass
    
    def sliding_window_from_chunks(self, chunk_generator: Iterator[np.ndarray], show_progress: bool = False) -> Iterator[np.ndarray]:
        """从数据块流中生成滑动窗口 - 极致内存优化版本"""
        buffer = None  # 初始化为None
        total_windows_generated = 0
        last_progress_update = time.time()
        
        try:
            for chunk in chunk_generator:
                if chunk.size == 0:
                    continue
                
                # MPS GPU加速的数据合并
                if buffer is None or buffer.size == 0:
                    buffer = chunk
                else:
                    if self.use_mps and buffer.size > 50000:  # 大数据集使用GPU加速
                        buffer = self.mps_accelerated_vstack([buffer, chunk])
                    else:
                        buffer = np.vstack([buffer, chunk])
                
                # 从缓冲区中生成窗口
                buffer_rows = buffer.shape[0]
                
                # 生成尽可能多的窗口，但保留一些数据作为下一次的起始
                max_start_idx = max(0, buffer_rows - self.window_size)
                
                # 优化窗口生成 - 使用numpy向量化操作替代循环
                if max_start_idx >= 0:
                    # 使用numpy的stride_tricks创建窗口视图，避免数据复制
                    window_indices = np.arange(0, max_start_idx + 1, self.step_size)
                    valid_indices = window_indices[window_indices + self.window_size <= buffer_rows]
                    
                    # 批量生成窗口
                    for start_idx in valid_indices:
                        window = buffer[start_idx:start_idx + self.window_size]
                        yield window
                        total_windows_generated += 1
                        
                        # 定期检查内存使用 - 降低检查频率
                        if total_windows_generated % 1000 == 0:
                            if self.get_memory_usage() > self.MEMORY_WARNING_THRESHOLD:
                                logger.warning(f"内存使用率较高: {self.get_memory_usage():.1f}%")
                                gc.collect()
                        
                        # 显示进度（避免过于频繁）
                        current_time = time.time()
                        if show_progress and current_time - last_progress_update > 5:  # 每5秒更新一次
                            logger.info(f"已生成 {total_windows_generated} 个窗口")
                            last_progress_update = current_time
                
                # 优化缓冲区管理 - 减少不必要的复制
                if buffer_rows > self.window_size * 2:  # 只在缓冲区较大时操作
                    keep_size = self.window_size - 1
                    buffer = buffer[-keep_size:] if keep_size > 0 else None
                
                # 清理临时内存
                del chunk
        
        except Exception as e:
            logger.error(f"滑动窗口生成器错误: {e}")
            raise
        finally:
            # 最后的清理
            if buffer is not None:
                del buffer
            gc.collect()
            
            if show_progress:
                logger.info(f"总共生成 {total_windows_generated} 个窗口")
    
    def process_small_file(self, file_path: str, num_features: int, file_class: str) -> np.ndarray:
        """
        处理小文件：小块流式处理
        
        适用于 < 10MB 的文件
        """
        logger.info("使用小块流式处理模式")
        
        has_header, detected_features = self.detect_csv_format(file_path)
        chunk_size = self.get_optimal_chunk_size(os.path.getsize(file_path) / (1024 * 1024), file_class)
        
        # 使用流式处理
        chunk_generator = self.stream_csv_data(file_path, chunk_size, has_header)
        window_generator = self.sliding_window_from_chunks(chunk_generator, show_progress=True)
        
        # 平衡数据收集 - 适中的批次容量
        temp_files = []
        batch_windows = []
        batch_size = max(1000, min(4000, chunk_size // 8))  # 保守的批次容量
        
        for window in window_generator:
            batch_windows.append(window)
            
            if len(batch_windows) >= batch_size:
                # 处理批次并保存到临时文件
                processed_batch = self._process_batch(batch_windows, detected_features)
                temp_file = os.path.join(self.temp_dir, f"small_{len(temp_files)}.npy")
                np.save(temp_file, processed_batch)
                temp_files.append(temp_file)
                
                # 清理内存
                del batch_windows, processed_batch
                batch_windows = []
                gc.collect()
        
        # 处理最后一批
        if batch_windows:
            processed_batch = self._process_batch(batch_windows, detected_features)
            temp_file = os.path.join(self.temp_dir, f"small_{len(temp_files)}.npy")
            np.save(temp_file, processed_batch)
            temp_files.append(temp_file)
            del batch_windows, processed_batch
        
        # 极致内存优先合并策略
        all_batches = []
        
        # 先合并内存中的批次
        if hasattr(self, '_memory_batches') and self._memory_batches:
            if self.use_mps and sum(b.size for b in self._memory_batches) > 100000:
                memory_merged = self.mps_accelerated_vstack(self._memory_batches)
            else:
                memory_merged = np.vstack(self._memory_batches)
            all_batches.append(memory_merged)
            delattr(self, '_memory_batches')  # 清理
        
        # 合并磁盘中的临时文件
        if temp_files:
            disk_merged = self._merge_temp_files_streaming(temp_files)
            if disk_merged is not None:
                all_batches.append(disk_merged)
        
        # 最终合并
        if all_batches:
            if len(all_batches) == 1:
                return all_batches[0]
            else:
                if self.use_mps:
                    return self.mps_accelerated_vstack(all_batches)
                else:
                    return np.vstack(all_batches)
        
        return None
    
    def process_medium_file(self, file_path: str, num_features: int, file_class: str) -> np.ndarray:
        """
        处理中等文件：中块流式处理
        
        适用于 10MB - 50MB 的文件
        """
        logger.info("使用中块流式处理模式")
        
        has_header, detected_features = self.detect_csv_format(file_path)
        chunk_size = self.get_optimal_chunk_size(os.path.getsize(file_path) / (1024 * 1024), file_class)
        
        # 平衡批次大小 - 考虑系统稳定性
        available_memory = self.get_available_memory_mb()
        batch_size = max(5000, min(25000, int(available_memory / 40)))  # 保守的批次大小
        
        logger.info(f"块大小: {chunk_size}, 批次大小: {batch_size}")
        
        # 使用流式处理
        chunk_generator = self.stream_csv_data(file_path, chunk_size, has_header)
        window_generator = self.sliding_window_from_chunks(chunk_generator, show_progress=True)
        
        # 极致批量数据处理 - 大幅减少临时文件
        temp_files = []
        batch_windows = []
        
        for window in window_generator:
            batch_windows.append(window)
            
            if len(batch_windows) >= batch_size:
                # 处理批次并保存到临时文件
                processed_batch = self._process_batch(batch_windows, detected_features)
                temp_file = os.path.join(self.temp_dir, f"medium_{len(temp_files)}.npy")
                np.save(temp_file, processed_batch)
                temp_files.append(temp_file)
                
                # 清理内存
                del batch_windows, processed_batch
                batch_windows = []
                
                # 定期检查内存 - 减少检查频率
                if len(temp_files) % 20 == 0:
                    gc.collect()
                    if self.get_memory_usage() > self.MEMORY_CRITICAL_THRESHOLD:
                        logger.warning(f"内存使用率: {self.get_memory_usage():.1f}%")
        
        # 处理最后一批
        if batch_windows:
            processed_batch = self._process_batch(batch_windows, detected_features)
            temp_file = os.path.join(self.temp_dir, f"medium_{len(temp_files)}.npy")
            np.save(temp_file, processed_batch)
            temp_files.append(temp_file)
            del batch_windows, processed_batch
        
        # 极致内存优先合并策略
        all_batches = []
        
        # 先合并内存中的批次
        if hasattr(self, '_memory_batches') and self._memory_batches:
            if self.use_mps and sum(b.size for b in self._memory_batches) > 100000:
                memory_merged = self.mps_accelerated_vstack(self._memory_batches)
            else:
                memory_merged = np.vstack(self._memory_batches)
            all_batches.append(memory_merged)
            delattr(self, '_memory_batches')  # 清理
        
        # 合并磁盘中的临时文件
        if temp_files:
            disk_merged = self._merge_temp_files_streaming(temp_files)
            if disk_merged is not None:
                all_batches.append(disk_merged)
        
        # 最终合并
        if all_batches:
            if len(all_batches) == 1:
                return all_batches[0]
            else:
                if self.use_mps:
                    return self.mps_accelerated_vstack(all_batches)
                else:
                    return np.vstack(all_batches)
        
        return None
    
    def process_large_file(self, file_path: str, num_features: int, file_class: str) -> np.ndarray:
        """
        处理大文件：大块流式处理
        
        适用于 50MB - 200MB 的文件
        """
        logger.info("使用大块流式处理模式")
        
        has_header, detected_features = self.detect_csv_format(file_path)
        chunk_size = self.get_optimal_chunk_size(os.path.getsize(file_path) / (1024 * 1024), file_class)
        
        # 平衡批次大小优化
        available_memory = self.get_available_memory_mb()
        batch_size = max(3000, min(15000, int(available_memory / 80)))  # 保守的批次大小
        
        logger.info(f"块大小: {chunk_size}, 批次大小: {batch_size}")
        
        # 使用流式处理
        chunk_generator = self.stream_csv_data(file_path, chunk_size, has_header)
        window_generator = self.sliding_window_from_chunks(chunk_generator, show_progress=True)
        
        # 极致批量数据处理 - 大幅减少临时文件
        temp_files = []
        batch_windows = []
        
        for window in window_generator:
            # 内存检查
            if self.get_memory_usage() > self.MEMORY_WARNING_THRESHOLD:
                self.wait_for_memory_available(required_memory_mb=150.0, max_wait_time=20)
            
            batch_windows.append(window)
            
            if len(batch_windows) >= batch_size:
                # 处理批次并保存到临时文件
                processed_batch = self._process_batch(batch_windows, detected_features)
                temp_file = os.path.join(self.temp_dir, f"large_{len(temp_files)}.npy")
                np.save(temp_file, processed_batch)
                temp_files.append(temp_file)
                
                # 清理内存
                del batch_windows, processed_batch
                batch_windows = []
                
                # 优化垃圾回收频率
                if len(temp_files) % 15 == 0:
                    gc.collect()
        
        # 处理最后一批
        if batch_windows:
            processed_batch = self._process_batch(batch_windows, detected_features)
            temp_file = os.path.join(self.temp_dir, f"large_{len(temp_files)}.npy")
            np.save(temp_file, processed_batch)
            temp_files.append(temp_file)
            del batch_windows, processed_batch
        
        # 极致内存优先合并策略
        all_batches = []
        
        # 先合并内存中的批次
        if hasattr(self, '_memory_batches') and self._memory_batches:
            if self.use_mps and sum(b.size for b in self._memory_batches) > 100000:
                memory_merged = self.mps_accelerated_vstack(self._memory_batches)
            else:
                memory_merged = np.vstack(self._memory_batches)
            all_batches.append(memory_merged)
            delattr(self, '_memory_batches')  # 清理
        
        # 合并磁盘中的临时文件
        if temp_files:
            disk_merged = self._merge_temp_files_streaming(temp_files)
            if disk_merged is not None:
                all_batches.append(disk_merged)
        
        # 最终合并
        if all_batches:
            if len(all_batches) == 1:
                return all_batches[0]
            else:
                if self.use_mps:
                    return self.mps_accelerated_vstack(all_batches)
                else:
                    return np.vstack(all_batches)
        
        return None
    
    def process_ultra_file(self, file_path: str, num_features: int, file_class: str) -> np.ndarray:
        """
        处理超大文件：极小块流式处理
        
        适用于 > 200MB 的文件
        """
        logger.info("使用极小块流式处理模式")
        
        has_header, detected_features = self.detect_csv_format(file_path)
        chunk_size = self.get_optimal_chunk_size(os.path.getsize(file_path) / (1024 * 1024), file_class)
        
        # 超大文件保守批次优化
        available_memory = self.get_available_memory_mb()
        batch_size = max(2000, min(10000, int(available_memory / 150)))  # 最保守的批次大小
        
        logger.info(f"极小块大小: {chunk_size}, 批次大小: {batch_size}")
        
        # 使用流式处理
        chunk_generator = self.stream_csv_data(file_path, chunk_size, has_header)
        window_generator = self.sliding_window_from_chunks(chunk_generator, show_progress=True)
        
        # 极致批量数据处理 - 大幅减少临时文件
        temp_files = []
        batch_windows = []
        window_count = 0
        
        for window in window_generator:
            # 优化内存检查频率 - 减少性能开销
            if window_count % 500 == 0:  # 每500个窗口检查一次
                memory_usage = self.get_memory_usage()
                if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:  # 只在严重情况下处理
                    logger.warning(f"内存使用率较高: {memory_usage:.1f}%")
                    self.wait_for_memory_available(required_memory_mb=100.0, max_wait_time=30)
            
            batch_windows.append(window)
            window_count += 1
            
            if len(batch_windows) >= batch_size:
                # 处理批次并保存到临时文件
                processed_batch = self._process_batch(batch_windows, detected_features)
                temp_file = os.path.join(self.temp_dir, f"ultra_{len(temp_files)}.npy")
                np.save(temp_file, processed_batch)
                temp_files.append(temp_file)
                
                # 清理内存
                del batch_windows, processed_batch
                batch_windows = []
                
                # 每个批次后进行垃圾回收
                gc.collect()
                
                # 优化中间合并策略 - 减少合并频率
                if len(temp_files) >= 200:  # 每200个临时文件合并一次
                    logger.info(f"中间合并 {len(temp_files)} 个临时文件")
                    merged_temp = self._merge_temp_files_streaming(temp_files)
                    
                    # 保存中间结果
                    intermediate_file = os.path.join(self.temp_dir, f"intermediate_{time.time()}.npy")
                    np.save(intermediate_file, merged_temp)
                    
                    # 替换临时文件列表
                    temp_files = [intermediate_file]
                    del merged_temp
                    gc.collect()
        
        # 处理最后一批
        if batch_windows:
            processed_batch = self._process_batch(batch_windows, detected_features)
            temp_file = os.path.join(self.temp_dir, f"ultra_{len(temp_files)}.npy")
            np.save(temp_file, processed_batch)
            temp_files.append(temp_file)
            del batch_windows, processed_batch
        
        # 最终合并临时文件
        if temp_files:
            return self._merge_temp_files_streaming(temp_files)
        
        return None
    
    def _process_batch(self, batch_windows: List[np.ndarray], num_features: int) -> np.ndarray:
        """处理单个批次 - 内存优化版本"""
        if not batch_windows:
            return np.array([], dtype=np.float32).reshape(0, self.window_size, 1)
        
        try:
            # 预分配内存，避免多次数组复制
            batch_size = len(batch_windows)
            
            if self.window_size == 1:
                # 对于窗口大小为1的特殊优化
                final_batch = np.empty((batch_size, 1, 1), dtype=np.float32)
                for i, window in enumerate(batch_windows):
                    final_batch[i, 0, 0] = window[0, 0] if window.ndim == 2 else window[0]
            else:
                # 预分配最终数组
                final_batch = np.empty((batch_size * num_features, self.window_size, 1), dtype=np.float32)
                
                # 使用向量化操作填充数据
                for i, window in enumerate(batch_windows):
                    start_idx = i * num_features
                    end_idx = start_idx + num_features
                    # 直接填充，避免中间转置操作
                    for j in range(num_features):
                        final_batch[start_idx + j, :, 0] = window[:, j]
            
            return final_batch
            
        except Exception as e:
            logger.error(f"批次处理错误: {e}")
            # 清理内存
            gc.collect()
            raise
    
    def _merge_temp_files_streaming(self, temp_files: List[str], cleanup: bool = True) -> np.ndarray:
        """流式合并临时文件 - 极致内存优化"""
        logger.info(f"流式合并 {len(temp_files)} 个临时文件")
        
        if not temp_files:
            return None
        
        if len(temp_files) == 1:
            # 只有一个文件，直接读取
            data = np.load(temp_files[0])
            if cleanup:
                os.remove(temp_files[0])
            return data
        
        # 多个文件需要分段合并
        final_temp_file = os.path.join(self.temp_dir, f"final_merge_{time.time()}.npy")
        total_rows = 0
        
        # 第一阶段：计算总行数和形状
        first_shape = None
        for temp_file in temp_files:
            data = np.load(temp_file)
            if first_shape is None:
                first_shape = data.shape[1:]
            total_rows += data.shape[0]
            del data
        
        logger.info(f"预估合并后形状: ({total_rows}, {first_shape})")
        
        # 第二阶段：直接流式写入，避免内存中的列表积累
        current_batch = []
        current_batch_size = 0
        max_batch_size = min(100000, total_rows // 5)  # 更保守的批次容量
        
        for temp_file in tqdm(temp_files, desc="合并进度"):
            # 优化内存检查 - 只在必要时检查
            if len(current_batch) % 10 == 0 and self.get_memory_usage() > self.MEMORY_CRITICAL_THRESHOLD:
                self.wait_for_memory_available(required_memory_mb=150.0, max_wait_time=20)
            
            data = np.load(temp_file)
            
            # 直接处理数据，避免积累列表
            if current_batch_size + data.shape[0] <= max_batch_size or not current_batch:
                current_batch.append(data)
                current_batch_size += data.shape[0]
            else:
                # 先处理当前批次
                if current_batch:
                    batch_merged = np.vstack(current_batch)
                    
                    # 写入文件
                    if not os.path.exists(final_temp_file):
                        np.save(final_temp_file, batch_merged)
                    else:
                        existing_data = np.load(final_temp_file)
                        combined = np.vstack([existing_data, batch_merged])
                        np.save(final_temp_file, combined)
                        del existing_data, combined
                    
                    del current_batch, batch_merged
                    current_batch = [data]  # 重新开始新批次
                    current_batch_size = data.shape[0]
                    gc.collect()
            
            if cleanup:
                os.remove(temp_file)
        
        # 处理最后一批
        if current_batch:
            batch_merged = np.vstack(current_batch)
            if not os.path.exists(final_temp_file):
                np.save(final_temp_file, batch_merged)
            else:
                existing_data = np.load(final_temp_file)
                combined = np.vstack([existing_data, batch_merged])
                np.save(final_temp_file, combined)
                del existing_data, combined
            del current_batch, batch_merged
        
        # 读取最终合并结果
        if os.path.exists(final_temp_file):
            final_data = np.load(final_temp_file)
            os.remove(final_temp_file)  # 清理最终临时文件
            
            # 洗牌（分批进行以节省内存）
            if final_data.shape[0] > 100000:  # 大数据集分批洗牌
                shuffled_data = self._shuffle_large_array(final_data)
                # 如果是内存映射文件，需要转换为常规数组并清理临时文件
                if isinstance(shuffled_data, np.memmap):
                    final_data = np.array(shuffled_data)  # 转换为常规数组
                    # 清理临时文件
                    temp_file = shuffled_data.filename
                    del shuffled_data
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                else:
                    final_data = shuffled_data
            else:
                np.random.seed(42)
                indices = np.arange(final_data.shape[0])
                np.random.shuffle(indices)
                final_data = final_data[indices]
            
            return final_data
        
        return None
    
    def _shuffle_large_array(self, data: np.ndarray) -> np.ndarray:
        """大数组分批洗牌以节省内存 - 优化版本"""
        logger.info(f"对大数组进行分批洗牌: {data.shape}")
        
        total_rows = data.shape[0]
        batch_size = min(200000, total_rows // 10)  # 进一步增大批次大小，减少IO操作
        
        # 使用内存映射文件进行高效洗牌
        shuffled_temp_file = os.path.join(self.temp_dir, f"shuffled_{time.time()}.npy")
        
        # 预分配输出文件
        output_memmap = np.memmap(shuffled_temp_file, dtype=data.dtype, mode='w+', 
                                 shape=data.shape)
        
        # 分批生成随机索引并写入，避免一次性创建大索引数组
        np.random.seed(42)
        
        # 创建部分索引并洗牌
        for start_idx in tqdm(range(0, total_rows, batch_size), desc="洗牌进度"):
            end_idx = min(start_idx + batch_size, total_rows)
            current_batch_size = end_idx - start_idx
            
            # 为当前批次生成随机索引
            batch_indices = np.arange(start_idx, end_idx)
            np.random.shuffle(batch_indices)
            
            # 直接写入内存映射文件
            output_memmap[start_idx:end_idx] = data[batch_indices]
            
            # 减少flush频率，每10个批次刷新一次
            if (start_idx // batch_size) % 10 == 0:
                output_memmap.flush()
            
            # 定期垃圾回收
            if start_idx % (batch_size * 10) == 0:
                gc.collect()
        
        # 最后确保所有数据写入磁盘
        output_memmap.flush()
        
        # 直接返回内存映射文件视图，避免内存复制
        # 注意：调用者需要负责清理这个文件
        return np.memmap(shuffled_temp_file, dtype=data.dtype, mode='r', shape=data.shape)
    
    def process_files_parallel(self, csv_files: List[str], max_workers: int = None) -> dict:
        """多进程并行处理文件 - 极致CPU利用"""
        if max_workers is None:
            max_workers = min(self.num_processes, len(csv_files))
        
        logger.info(f"使用 {max_workers} 个进程并行处理 {len(csv_files)} 个文件")
        
        all_results = {}
        
        # 按文件大小分组，大文件优先处理
        csv_files_with_size = [(f, os.path.getsize(f)) for f in csv_files]
        csv_files_with_size.sort(key=lambda x: x[1], reverse=True)  # 大到小排序
        sorted_files = [f[0] for f in csv_files_with_size]
        
        # 准备参数
        args_list = [(file_path, self.input_folder, self.window_size, self.step_size, self.skip_files) 
                     for file_path in sorted_files]
        
        try:
            with Pool(processes=max_workers) as pool:
                # 使用tqdm显示进度
                results = list(tqdm(
                    pool.imap(process_single_file_worker, args_list),
                    total=len(csv_files),
                    desc="并行处理进度"
                ))
                
                # 整理结果
                for result in results:
                    all_results[result['file_name']] = result
        
        except Exception as e:
            logger.error(f"并行处理框架错误: {e}")
            # 回退到串行处理
            logger.warning("回退到串行处理模式")
            return self.process_files_sequential(csv_files)
        
        return all_results
    
    def process_files_sequential(self, csv_files: List[str]) -> dict:
        """串行处理文件 - 作为并行处理的回退方案"""
        all_results = {}
        successful_count = 0
        error_count = 0
        skipped_count = 0
        
        for i, file_path in enumerate(tqdm(csv_files, desc="串行处理进度")):
            result = self.process_file(file_path)
            all_results[result['file_name']] = result
            
            if result['status'] == 'success':
                successful_count += 1
            elif result['status'] == 'error':
                error_count += 1
            elif result['status'] == 'skipped':
                skipped_count += 1
            
            # 优化清理频率 - 降低性能影响
            if (i + 1) % 20 == 0:  # 每20个文件后清理
                gc.collect()  # 垃圾回收
                logger.info(f"已处理 {i+1}/{len(csv_files)} 个文件 - 成功: {successful_count}, 错误: {error_count}, 跳过: {skipped_count}")
        
        return all_results
    
    def _merge_temp_files(self, temp_files: List[str], cleanup: bool = False) -> np.ndarray:
        """保留原方法作为兼容，但默认使用流式合并"""
        return self._merge_temp_files_streaming(temp_files, cleanup)
    
    def process_file(self, file_path: str) -> dict:
        """
        处理单个文件的主入口 - 极致内存优化版本
        """
        file_name = os.path.basename(file_path)
        file_name_without_ext = os.path.splitext(file_name)[0]
        
        try:
            # 检查是否需要跳过该文件
            if self.should_skip_file(file_path):
                logger.info(f"跳过文件: {file_name} (在跳过列表中)")
                return {
                    'file_name': file_name,
                    'status': 'skipped',
                    'reason': 'file_in_skip_list'
                }
            
            # 检查输出文件是否已存在
            save_path = os.path.join(self.output_folder, f"{file_name_without_ext}.npy")
            if os.path.exists(save_path):
                logger.info(f"文件 {file_name} 的输出已存在，跳过处理")
                return {
                    'file_name': file_name,
                    'status': 'skipped',
                    'reason': 'output_file_already_exists',
                    'save_path': save_path
                }

            # 分类文件
            file_class, file_size_mb = self.classify_file(file_path)
            logger.info(f"处理 {file_name} ({file_size_mb:.2f}MB) - 类别: {file_class}")
            
            # 检查内存状态
            memory_usage = self.get_memory_usage()
            available_memory = self.get_available_memory_mb()
            logger.info(f"处理前内存状态: 使用率 {memory_usage:.1f}%, 可用 {available_memory:.1f}MB")
            
            # 如果内存不足，等待或跳过
            if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:
                logger.warning(f"内存使用率过高 ({memory_usage:.1f}%)，等待释放...")
                self.wait_for_memory_available(required_memory_mb=200.0, max_wait_time=60)
            
            # 检测文件格式和特征数
            has_header, num_features = self.detect_csv_format(file_path)
            
            # 估算文件行数（简单估算）
            estimated_rows = int(file_size_mb * 1024 * 1024 / (num_features * 4))  # 假设每个数值4字节
            
            if estimated_rows < self.window_size:
                return {
                    'file_name': file_name, 
                    'status': 'skipped',
                    'reason': f'insufficient_rows (estimated {estimated_rows}, requires at least {self.window_size} rows)',
                    'original_shape': (estimated_rows, num_features)
                }
            
            logger.info(f"估算数据形状: ({estimated_rows}, {num_features})")
            
            # 根据文件类别选择处理策略（不再需要先加载数据）
            if file_class == "small":
                processed_data = self.process_small_file(file_path, num_features, file_class)
            elif file_class == "medium":
                processed_data = self.process_medium_file(file_path, num_features, file_class)
            elif file_class == "large":
                processed_data = self.process_large_file(file_path, num_features, file_class)
            else:  # ultra
                processed_data = self.process_ultra_file(file_path, num_features, file_class)
            
            # 强制垃圾回收
            gc.collect()
            
            if processed_data is None:
                logger.error(f"处理 {file_name} 失败：无数据返回")
                return {'file_name': file_name, 'status': 'error', 'error': 'No data returned from processing'}
            
            # 保存结果
            save_path = os.path.join(self.output_folder, f"{file_name_without_ext}.npy")
            np.save(save_path, processed_data)
            
            file_size_mb_out = os.path.getsize(save_path) / (1024 * 1024)
            final_shape = processed_data.shape
            
            del processed_data
            gc.collect()
            
            # 检查处理后内存状态
            final_memory_usage = self.get_memory_usage()
            logger.info(f"完成 {file_name} - 形状: {final_shape}, 大小: {file_size_mb_out:.2f}MB, 内存使用: {final_memory_usage:.1f}%")
            
            return {
                'file_name': file_name,
                'status': 'success', 
                'original_shape': (estimated_rows, num_features),
                'final_shape': final_shape,
                'save_path': save_path,
                'file_size_mb': file_size_mb_out,
                'processing_class': file_class,
                'memory_usage_before': memory_usage,
                'memory_usage_after': final_memory_usage
            }
            
        except Exception as e:
            logger.error(f"处理 {file_name} 时发生错误: {e}")
            
            # 错误后的清理
            gc.collect()
            
            # 如果是内存相关错误，等待并重试
            if "memory" in str(e).lower() or "MemoryError" in str(e):
                logger.warning(f"检测到内存错误，等待后可能重试...")
                self.wait_for_memory_available(required_memory_mb=300.0, max_wait_time=120)
            
            return {'file_name': file_name, 'status': 'error', 'error': str(e)}
    
    def process_all_files(self) -> dict:
        """处理所有文件 - 极致内存优化版本"""
        csv_files = glob.glob(os.path.join(self.input_folder, '*.csv'))
        if not csv_files:
            logger.warning(f"在 {self.input_folder} 中未找到CSV文件")
            return {}
        
        # 按文件大小排序（从小到大）
        csv_files_with_size = [(f, os.path.getsize(f)) for f in csv_files]
        csv_files_with_size.sort(key=lambda x: x[1])
        csv_files = [f[0] for f in csv_files_with_size]
        
        # 显示文件大小分布
        total_size_mb = sum(size for _, size in csv_files_with_size) / (1024 * 1024)
        logger.info(f"开始处理 {len(csv_files)} 个文件（总大小: {total_size_mb:.1f}MB）")
        
        # 统计文件类别分布
        file_classes = {'small': 0, 'medium': 0, 'large': 0, 'ultra': 0}
        for file_path, size in csv_files_with_size:
            size_mb = size / (1024 * 1024)
            if size_mb < self.SMALL_FILE_THRESHOLD:
                file_classes['small'] += 1
            elif size_mb < self.MEDIUM_FILE_THRESHOLD:
                file_classes['medium'] += 1
            elif size_mb < self.LARGE_FILE_THRESHOLD:
                file_classes['large'] += 1
            else:
                file_classes['ultra'] += 1
        
        logger.info(f"文件分布: 小文件{file_classes['small']}个, 中等{file_classes['medium']}个, 大文件{file_classes['large']}个, 超大{file_classes['ultra']}个")
        
        # 自动选择并行或串行处理模式
        total_size_mb = sum(os.path.getsize(f) for f in csv_files) / (1024 * 1024)
        use_parallel = len(csv_files) > 4 and total_size_mb > 100  # 文件超过4个且总大小超过100MB
        
        if use_parallel and self.num_processes > 1:
            logger.info(f"启用并行处理模式 - 文件数: {len(csv_files)}, 总大小: {total_size_mb:.1f}MB")
            all_results = self.process_files_parallel(csv_files)
        else:
            logger.info(f"使用串行处理模式 - 文件数: {len(csv_files)}, 总大小: {total_size_mb:.1f}MB")
            all_results = self.process_files_sequential(csv_files)
        
        # 统计结果
        successful_count = sum(1 for r in all_results.values() if r['status'] == 'success')
        error_count = sum(1 for r in all_results.values() if r['status'] == 'error')
        skipped_count = sum(1 for r in all_results.values() if r['status'] == 'skipped')
        
        # 最终清理
        self.force_cleanup()
        
        logger.info(f"处理完成：{successful_count}/{len(csv_files)} 个文件成功, {error_count} 个错误, {skipped_count} 个跳过")
        return all_results


def process_multiple_window_sizes_ultra_optimized(input_folder='all_datasets',
                                                window_sizes=None,
                                                step_size=1):
    """
    平衡优化的多窗口大小处理函数
    """
    if window_sizes is None:
        window_sizes = [1, 16, 32, 64, 128, 256]  # 处理所有窗口大小
    
    logger.info(f"开始平衡优化处理 - 窗口大小: {window_sizes}")
    
    all_results = {}
    
    # 使用tqdm显示窗口大小处理进度
    for window_size in tqdm(window_sizes, desc="窗口大小处理进度"):
        logger.info(f"处理窗口大小: {window_size}")
        
        processor = UltraOptimizedDatasetProcessor(
            input_folder=input_folder,
            window_size=window_size,
            step_size=step_size,
            skip_files=['kaggle_web_traffic_dataset_without_missing_values.csv']
        )
        
        results = processor.process_all_files()
        all_results[window_size] = results
        
        # 清理处理器
        processor.force_cleanup()
        # 强制清理内存
        del processor
        gc.collect()
        
        # 检查内存状态
        memory_usage = psutil.virtual_memory().percent
        if memory_usage > 80:
            logger.warning(f"窗口大小 {window_size} 处理完成后内存使用率较高: {memory_usage:.1f}%")
            time.sleep(5)  # 等待一段时间让系统释放内存
        
        logger.info(f"窗口大小 {window_size} 处理完成")
    
    return all_results


def main():
    """主程序入口"""
    logger.info("启动平衡优化数据集处理...")
    
    # 处理所有窗口大小
    # window_sizes = [1, 16, 32, 64, 128, 256]
    window_sizes = [256]
    
    all_results = process_multiple_window_sizes_ultra_optimized(
        input_folder='normalized',
        window_sizes=window_sizes,
        step_size=1
    )
    
    # 打印结果统计
    logger.info("\n" + "="*80)
    logger.info("处理结果统计:")
    logger.info("="*80)
    
    for window_size, results in all_results.items():
        successful = sum(1 for r in results.values() if r['status'] == 'success')
        skipped = sum(1 for r in results.values() if r['status'] == 'skipped')
        error = sum(1 for r in results.values() if r['status'] == 'error')
        
        logger.info(f"\n窗口大小 {window_size}:")
        logger.info(f"  成功: {successful}, 跳过: {skipped}, 错误: {error}")
        
        # 按处理类别统计
        if successful > 0:
            processing_classes = {}
            for result in results.values():
                if result['status'] == 'success':
                    cls = result.get('processing_class', 'unknown')
                    processing_classes[cls] = processing_classes.get(cls, 0) + 1
            
            logger.info("  处理策略分布:")
            for cls, count in processing_classes.items():
                logger.info(f"    {cls}: {count} 个文件")
    
    logger.info("\n平衡优化处理完成！")


if __name__ == "__main__":
    main()