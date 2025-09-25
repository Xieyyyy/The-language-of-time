#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
实用安全的时间序列数据处理脚本

平衡安全性和实用性：
- 内存使用率超过70%时警告
- 内存使用率超过80%时暂停
- 合理的处理块大小和批次
- 仍保持安全机制但更实用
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
from typing import Tuple, Optional, List, Iterator
from pathlib import Path
from tqdm import tqdm

# 配置日志系统
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('practical_safe_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class PracticalSafeDatasetProcessor:
    """
    实用安全的数据集处理器
    
    在安全性和效率之间找到平衡点
    """
    
    # 实用的内存阈值设置
    MEMORY_WARNING_THRESHOLD = 70.0    # 70%时警告
    MEMORY_CRITICAL_THRESHOLD = 80.0   # 80%时暂停
    
    # 合理的处理块大小
    SMALL_CHUNK = 5000       # 小块大小
    MEDIUM_CHUNK = 10000     # 中等块大小
    LARGE_CHUNK = 20000      # 大块大小
    
    # 批处理配置
    MAX_BATCH_SIZE = 1000    # 合理的批次大小
    
    def __init__(self, input_folder: str = 'normalized', window_size: int = 16, 
                 step_size: int = 1, skip_files: list = None):
        """初始化实用安全处理器"""
        
        self.input_folder = input_folder
        self.window_size = window_size
        self.step_size = step_size
        self.output_folder = f'patched_datasets_{window_size}_practical'
        self.skip_files = skip_files or ['kaggle_web_traffic_dataset_without_missing_values.csv']
        
        # 创建输出文件夹
        os.makedirs(self.output_folder, exist_ok=True)
        
        # 创建临时目录
        self.temp_dir = tempfile.mkdtemp(prefix=f'practical_safe_{window_size}_')
        
        # 初始内存检查
        initial_memory = psutil.virtual_memory().percent
        logger.info(f"初始内存使用率: {initial_memory:.1f}%")
        
        if initial_memory > self.MEMORY_WARNING_THRESHOLD:
            logger.warning(f"初始内存使用率较高，但继续处理...")
            # 不强制等待，只是警告
        
        logger.info(f"实用安全处理器初始化完成 - 窗口: {window_size}")
        logger.info(f"输出目录: {self.output_folder}")
    
    def __del__(self):
        """清理资源"""
        self.cleanup()
    
    def cleanup(self):
        """清理临时文件"""
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
                logger.info(f"清理临时目录: {self.temp_dir}")
            except:
                pass
        gc.collect()
    
    def check_memory_and_wait(self, max_wait_time: int = 30):
        """检查内存，必要时短暂等待"""
        memory_usage = psutil.virtual_memory().percent
        
        if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:
            logger.warning(f"内存使用率较高: {memory_usage:.1f}%，等待释放...")
            start_time = time.time()
            
            while time.time() - start_time < max_wait_time:
                gc.collect()
                time.sleep(2)
                memory_usage = psutil.virtual_memory().percent
                
                if memory_usage < self.MEMORY_WARNING_THRESHOLD:
                    logger.info(f"内存已降至安全水平: {memory_usage:.1f}%")
                    return
                
                logger.info(f"等待中... 内存: {memory_usage:.1f}%")
            
            logger.warning(f"等待超时，继续处理（内存: {memory_usage:.1f}%）")
    
    def get_chunk_size(self, file_size_mb: float) -> int:
        """根据文件大小选择合适的块大小"""
        memory_usage = psutil.virtual_memory().percent
        
        base_chunk = self.SMALL_CHUNK
        if file_size_mb < 10:
            base_chunk = self.SMALL_CHUNK
        elif file_size_mb < 50:
            base_chunk = self.MEDIUM_CHUNK
        else:
            base_chunk = self.LARGE_CHUNK
        
        # 根据内存调整
        if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:
            base_chunk = max(1000, base_chunk // 2)
        elif memory_usage < 50:
            base_chunk = min(base_chunk * 2, 50000)
        
        return base_chunk
    
    def detect_csv_format(self, file_path: str) -> Tuple[bool, int]:
        """检测CSV格式"""
        try:
            sample = pd.read_csv(file_path, nrows=5, header=None)
            
            # 检查第一行是否为数值
            has_header = False
            try:
                pd.to_numeric(sample.iloc[0], errors='raise')
            except:
                has_header = True
            
            if has_header:
                sample = pd.read_csv(file_path, nrows=5, header=0)
                numeric_cols = sample.select_dtypes(include=[np.number]).columns
                num_features = len(numeric_cols) if len(numeric_cols) > 0 else sample.shape[1]
            else:
                num_features = sample.shape[1]
            
            del sample
            gc.collect()
            
            return has_header, num_features
        
        except Exception as e:
            logger.error(f"检测CSV格式失败: {e}")
            return False, 1
    
    def stream_csv_data(self, file_path: str, chunk_size: int, has_header: bool) -> Iterator[np.ndarray]:
        """流式读取CSV数据"""
        try:
            reader_params = {
                'chunksize': chunk_size,
                'na_values': ['', ' ', 'NULL', 'null', 'NaN', 'nan'],
                'keep_default_na': True
            }
            
            if has_header:
                reader_params['header'] = 0
            else:
                reader_params['header'] = None
            
            chunk_reader = pd.read_csv(file_path, **reader_params)
            
            for chunk_idx, chunk in enumerate(chunk_reader):
                try:
                    # 定期检查内存
                    if chunk_idx % 10 == 0:
                        self.check_memory_and_wait(max_wait_time=10)
                    
                    # 处理数据
                    if has_header:
                        numeric_cols = chunk.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            chunk = chunk[numeric_cols]
                        else:
                            chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    else:
                        chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    
                    chunk = chunk.fillna(0.0)
                    
                    if chunk.empty:
                        continue
                    
                    data_chunk = chunk.values.astype(np.float32)
                    
                    if data_chunk.size == 0:
                        continue
                    
                    del chunk
                    yield data_chunk
                
                except Exception as e:
                    logger.error(f"处理块 {chunk_idx} 时出错: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            raise
    
    def generate_sliding_windows(self, chunk_generator: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        """生成滑动窗口"""
        buffer = []
        windows_generated = 0
        
        try:
            for chunk in chunk_generator:
                # 将chunk数据逐行添加到buffer
                for row in chunk:
                    buffer.append(row)
                    
                    # 生成窗口
                    if len(buffer) >= self.window_size:
                        window = np.array(buffer[:self.window_size], dtype=np.float32)
                        
                        if window.shape[0] == self.window_size:
                            if window.ndim == 1:
                                window = window.reshape(self.window_size, 1)
                            
                            yield window.reshape(1, self.window_size, window.shape[1])
                            windows_generated += 1
                        
                        # 移动窗口
                        for _ in range(self.step_size):
                            if buffer:
                                buffer.pop(0)
                    
                    # 定期检查内存
                    if windows_generated % 1000 == 0 and windows_generated > 0:
                        memory_usage = psutil.virtual_memory().percent
                        if memory_usage > self.MEMORY_WARNING_THRESHOLD:
                            logger.warning(f"窗口生成中内存使用: {memory_usage:.1f}%")
                            gc.collect()
                
                del chunk
        
        except Exception as e:
            logger.error(f"滑动窗口生成错误: {e}")
            raise
        finally:
            buffer.clear()
            gc.collect()
            logger.info(f"滑动窗口生成完成，总计: {windows_generated} 个")
    
    def process_file(self, file_path: str) -> Optional[str]:
        """处理单个文件"""
        file_name = os.path.basename(file_path)
        file_name_without_ext = os.path.splitext(file_name)[0]
        
        logger.info(f"处理文件: {file_name}")
        
        try:
            # 检查输出文件是否存在
            output_path = os.path.join(self.output_folder, f"{file_name_without_ext}.npy")
            if os.path.exists(output_path):
                logger.info(f"输出文件已存在，跳过: {file_name}")
                return output_path
            
            # 检查文件大小
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            logger.info(f"文件大小: {file_size_mb:.2f}MB")
            
            # 检测格式
            has_header, num_features = self.detect_csv_format(file_path)
            logger.info(f"格式检测: 表头={has_header}, 特征数={num_features}")
            
            # 获取处理参数
            chunk_size = self.get_chunk_size(file_size_mb)
            logger.info(f"使用块大小: {chunk_size}")
            
            # 处理数据
            chunk_gen = self.stream_csv_data(file_path, chunk_size, has_header)
            window_gen = self.generate_sliding_windows(chunk_gen)
            
            # 收集窗口数据
            all_windows = []
            batch_count = 0
            
            for window in tqdm(window_gen, desc=f"处理 {file_name}"):
                all_windows.append(window)
                
                # 达到批次大小时保存
                if len(all_windows) >= self.MAX_BATCH_SIZE:
                    batch_data = np.vstack(all_windows)
                    temp_file = os.path.join(self.temp_dir, f"batch_{batch_count}.npy")
                    np.save(temp_file, batch_data)
                    
                    del all_windows, batch_data
                    all_windows = []
                    batch_count += 1
                    gc.collect()
            
            # 处理最后一批
            if all_windows:
                batch_data = np.vstack(all_windows)
                temp_file = os.path.join(self.temp_dir, f"batch_{batch_count}.npy")
                np.save(temp_file, batch_data)
                del all_windows, batch_data
                gc.collect()
                batch_count += 1
            
            if batch_count == 0:
                logger.warning(f"未生成任何数据: {file_name}")
                return None
            
            # 合并所有批次
            logger.info(f"合并 {batch_count} 个批次...")
            all_batches = []
            
            for i in range(batch_count):
                temp_file = os.path.join(self.temp_dir, f"batch_{i}.npy")
                if os.path.exists(temp_file):
                    batch_data = np.load(temp_file)
                    all_batches.append(batch_data)
                    os.remove(temp_file)
            
            if all_batches:
                final_data = np.vstack(all_batches)
                
                # 简单洗牌
                if final_data.shape[0] > 1:
                    indices = np.arange(final_data.shape[0])
                    np.random.shuffle(indices)
                    final_data = final_data[indices]
                
                # 保存结果
                np.save(output_path, final_data)
                file_size_mb_out = os.path.getsize(output_path) / (1024 * 1024)
                
                logger.info(f"完成: {file_name}, 形状: {final_data.shape}, 大小: {file_size_mb_out:.2f}MB")
                
                del final_data, all_batches
                gc.collect()
                
                return output_path
            
            return None
        
        except Exception as e:
            logger.error(f"处理文件失败 {file_name}: {e}")
            return None
    
    def process_all_files(self) -> dict:
        """处理所有文件"""
        csv_files = glob.glob(os.path.join(self.input_folder, '*.csv'))
        if not csv_files:
            logger.warning(f"在 {self.input_folder} 中未找到CSV文件")
            return {}
        
        logger.info(f"找到 {len(csv_files)} 个CSV文件")
        
        results = {}
        successful = 0
        failed = 0
        skipped = 0
        
        for file_path in csv_files:
            file_name = os.path.basename(file_path)
            
            # 检查跳过列表
            if any(skip in file_path for skip in self.skip_files):
                logger.info(f"跳过文件: {file_name}")
                results[file_name] = {'status': 'skipped', 'reason': 'in_skip_list'}
                skipped += 1
                continue
            
            output_path = self.process_file(file_path)
            
            if output_path:
                results[file_name] = {
                    'status': 'success',
                    'output_path': output_path,
                    'file_size_mb': os.path.getsize(output_path) / (1024 * 1024)
                }
                successful += 1
            else:
                results[file_name] = {'status': 'failed'}
                failed += 1
            
            # 处理间隔的清理
            gc.collect()
        
        logger.info(f"处理完成: 成功 {successful}, 失败 {failed}, 跳过 {skipped}")
        return results


def process_multiple_window_sizes(input_folder='normalized', 
                                window_sizes=None, 
                                step_size=1,
                                skip_files=None):
    """
    处理多个窗口大小
    """
    if window_sizes is None:
        window_sizes = [16, 32, 64, 128, 256]
    
    if skip_files is None:
        skip_files = ['kaggle_web_traffic_dataset_without_missing_values.csv']
    
    logger.info(f"开始处理多个窗口大小: {window_sizes}")
    all_results = {}
    
    for window_size in window_sizes:
        logger.info(f"\n{'='*60}")
        logger.info(f"开始处理窗口大小: {window_size}")
        logger.info(f"{'='*60}")
        
        try:
            processor = PracticalSafeDatasetProcessor(
                input_folder=input_folder,
                window_size=window_size,
                step_size=step_size,
                skip_files=skip_files
            )
            
            # 处理前内存状态
            initial_memory = psutil.virtual_memory().percent
            logger.info(f"处理窗口 {window_size} 前内存使用率: {initial_memory:.1f}%")
            
            results = processor.process_all_files()
            all_results[window_size] = results
            
            # 统计结果
            successful = sum(1 for r in results.values() if r['status'] == 'success')
            failed = sum(1 for r in results.values() if r['status'] == 'failed')
            skipped = sum(1 for r in results.values() if r['status'] == 'skipped')
            
            if successful > 0:
                total_size = sum(r.get('file_size_mb', 0) for r in results.values() if r['status'] == 'success')
                logger.info(f"窗口 {window_size} 结果: 成功 {successful}, 失败 {failed}, 跳过 {skipped}")
                logger.info(f"窗口 {window_size} 总输出: {total_size:.1f}MB")
            
            # 清理处理器
            processor.cleanup()
            del processor
            gc.collect()
            
            # 处理后内存状态
            final_memory = psutil.virtual_memory().percent
            logger.info(f"处理窗口 {window_size} 后内存使用率: {final_memory:.1f}%")
            
            # 如果内存使用率过高，等待释放
            if final_memory > 75:
                logger.warning(f"窗口 {window_size} 处理后内存较高，等待释放...")
                time.sleep(10)
                for _ in range(3):
                    gc.collect()
                    time.sleep(2)
                
                final_memory_after_cleanup = psutil.virtual_memory().percent
                logger.info(f"清理后内存使用率: {final_memory_after_cleanup:.1f}%")
        
        except Exception as e:
            logger.error(f"处理窗口大小 {window_size} 时发生错误: {e}")
            all_results[window_size] = {'error': str(e)}
            
            # 强制清理
            gc.collect()
            time.sleep(5)
    
    return all_results


def main():
    """主程序 - 多窗口大小处理"""
    logger.info("启动实用安全数据集处理 - 多窗口版本...")
    
    try:
        # 处理多个窗口大小
        window_sizes = [16, 32, 64, 128, 256]
        
        all_results = process_multiple_window_sizes(
            input_folder='normalized',
            window_sizes=window_sizes,
            step_size=1,
            skip_files=['kaggle_web_traffic_dataset_without_missing_values.csv']
        )
        
        # 打印总体结果统计
        logger.info(f"\n{'='*80}")
        logger.info("总体处理结果统计:")
        logger.info(f"{'='*80}")
        
        total_successful = 0
        total_failed = 0
        total_skipped = 0
        total_size_mb = 0.0
        
        for window_size, results in all_results.items():
            if 'error' in results:
                logger.error(f"窗口 {window_size}: 处理失败 - {results['error']}")
                continue
                
            successful = sum(1 for r in results.values() if r['status'] == 'success')
            failed = sum(1 for r in results.values() if r['status'] == 'failed')
            skipped = sum(1 for r in results.values() if r['status'] == 'skipped')
            size_mb = sum(r.get('file_size_mb', 0) for r in results.values() if r['status'] == 'success')
            
            logger.info(f"窗口 {window_size:3d}: 成功 {successful:2d}, 失败 {failed:2d}, 跳过 {skipped:2d}, 大小 {size_mb:8.1f}MB")
            
            total_successful += successful
            total_failed += failed
            total_skipped += skipped
            total_size_mb += size_mb
        
        logger.info(f"\n总计:")
        logger.info(f"成功: {total_successful}, 失败: {total_failed}, 跳过: {total_skipped}")
        logger.info(f"总输出大小: {total_size_mb:.1f}MB ({total_size_mb/1024:.2f}GB)")
        
        # 显示输出目录
        logger.info(f"\n输出目录:")
        for window_size in window_sizes:
            output_dir = f'patched_datasets_{window_size}_practical'
            if os.path.exists(output_dir):
                dir_size = sum(os.path.getsize(os.path.join(output_dir, f)) 
                             for f in os.listdir(output_dir) 
                             if os.path.isfile(os.path.join(output_dir, f)))
                dir_size_mb = dir_size / (1024 * 1024)
                file_count = len([f for f in os.listdir(output_dir) 
                                if f.endswith('.npy')])
                logger.info(f"  {output_dir}: {file_count} 文件, {dir_size_mb:.1f}MB")
        
    except Exception as e:
        logger.error(f"程序异常: {e}")
        return 1
    
    logger.info("\n实用安全多窗口处理完成!")
    return 0


if __name__ == "__main__":
    exit(main())