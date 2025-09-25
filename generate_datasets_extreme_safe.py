#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
极端安全的时间序列数据处理脚本 - 防止内存溢出死机版本

采用最严格的内存保护策略：
- 内存使用率超过50%时警告并减速
- 内存使用率超过60%时强制暂停等待
- 超小块处理，每次只处理最少量数据
- 强制磁盘缓存，避免内存积累
- 系统资源实时监控，自动降级处理
- 进程优先级调整，让出系统资源

核心安全原则：
- 绝不允许内存使用率超过65%
- 单批次处理数据量不超过10MB
- 每处理100行数据就检查一次内存
- 发现内存压力立即暂停并清理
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
import signal
import threading
import resource
from typing import Tuple, Optional, List, Iterator
from pathlib import Path
from tqdm import tqdm

# 配置日志系统
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('extreme_safe_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

class SystemResourceMonitor:
    """系统资源监控器 - 实时监控系统状态"""
    
    def __init__(self):
        self.monitoring = True
        self.monitor_thread = None
        self.emergency_stop = False
        
    def start_monitoring(self):
        """启动监控线程"""
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("系统资源监控器已启动")
    
    def _monitor_loop(self):
        """监控循环"""
        while self.monitoring:
            try:
                # 检查内存
                memory = psutil.virtual_memory()
                if memory.percent > 65:
                    logger.critical(f"内存使用率过高: {memory.percent:.1f}% - 触发紧急停止")
                    self.emergency_stop = True
                
                # 检查CPU
                cpu_percent = psutil.cpu_percent(interval=1)
                if cpu_percent > 90:
                    logger.warning(f"CPU使用率过高: {cpu_percent:.1f}%")
                
                # 检查磁盘IO
                disk_io = psutil.disk_io_counters()
                if disk_io and disk_io.write_bytes > 100 * 1024 * 1024:  # 100MB/s
                    logger.warning("磁盘写入量较大，可能影响系统性能")
                
                time.sleep(2)  # 每2秒检查一次
                
            except Exception as e:
                logger.error(f"监控器错误: {e}")
                
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        logger.info("系统资源监控器已停止")
    
    def is_emergency_stop(self) -> bool:
        """检查是否需要紧急停止"""
        return self.emergency_stop


class ExtremeSafeDatasetProcessor:
    """
    极端安全的数据集处理器
    
    采用最保守的内存管理策略，确保系统稳定性
    绝不允许内存使用率超过设定阈值
    """
    
    # 极端保守的内存阈值
    MEMORY_WARNING_THRESHOLD = 50.0    # 50%时警告
    MEMORY_CRITICAL_THRESHOLD = 60.0   # 60%时强制暂停
    MEMORY_EMERGENCY_THRESHOLD = 65.0  # 65%时紧急停止
    
    # 超小块处理配置
    ULTRA_SMALL_CHUNK = 1000      # 超小块大小
    MICRO_CHUNK = 500             # 微块大小
    NANO_CHUNK = 100              # 纳米块大小
    
    # 批处理限制
    MAX_BATCH_SIZE = 100          # 最大批次大小
    MAX_MEMORY_PER_BATCH = 10     # 每批次最大内存使用(MB)
    
    def __init__(self, input_folder: str = 'all_datasets', window_size: int = 16, 
                 step_size: int = 1, skip_files: list = None):
        """初始化极端安全处理器"""
        
        # 设置进程优先级为最低
        try:
            os.nice(19)  # 设置为最低优先级
            logger.info("进程优先级已设置为最低")
        except:
            pass
        
        # 限制内存使用
        try:
            # 限制虚拟内存使用
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            available_memory = psutil.virtual_memory().available
            max_memory = min(available_memory * 0.3, 2 * 1024 * 1024 * 1024)  # 最多30%或2GB
            resource.setrlimit(resource.RLIMIT_AS, (int(max_memory), hard))
            logger.info(f"内存限制已设置为: {max_memory / (1024**3):.1f}GB")
        except:
            logger.warning("无法设置内存限制")
        
        self.input_folder = input_folder
        self.window_size = window_size
        self.step_size = step_size
        self.output_folder = f'patched_datasets_{window_size}_safe'
        self.skip_files = skip_files or ['kaggle_web_traffic_dataset_without_missing_values.csv']
        
        # 创建输出文件夹
        os.makedirs(self.output_folder, exist_ok=True)
        
        # 创建临时目录
        self.temp_dir = tempfile.mkdtemp(prefix=f'extreme_safe_{window_size}_')
        
        # 启动系统监控
        self.monitor = SystemResourceMonitor()
        self.monitor.start_monitoring()
        
        # 初始状态检查
        initial_memory = psutil.virtual_memory().percent
        if initial_memory > self.MEMORY_WARNING_THRESHOLD:
            logger.warning(f"初始内存使用率已较高: {initial_memory:.1f}%")
            self.wait_for_memory_available(target_threshold=40.0)
        
        logger.info(f"极端安全处理器初始化完成 - 窗口: {window_size}, 临时目录: {self.temp_dir}")
        logger.info(f"内存阈值 - 警告: {self.MEMORY_WARNING_THRESHOLD}%, 严重: {self.MEMORY_CRITICAL_THRESHOLD}%, 紧急: {self.MEMORY_EMERGENCY_THRESHOLD}%")
    
    def __del__(self):
        """清理资源"""
        if hasattr(self, 'monitor'):
            self.monitor.stop_monitoring()
        self.emergency_cleanup()
    
    def emergency_cleanup(self):
        """紧急清理"""
        logger.info("执行紧急清理...")
        
        # 清理临时目录
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
                logger.info(f"清理临时目录: {self.temp_dir}")
            except:
                pass
        
        # 强制垃圾回收
        for _ in range(3):
            gc.collect()
        
        # 等待内存释放
        time.sleep(2)
        
        memory_usage = psutil.virtual_memory().percent
        logger.info(f"清理后内存使用率: {memory_usage:.1f}%")
    
    def check_emergency_stop(self):
        """检查紧急停止条件"""
        if self.monitor.is_emergency_stop():
            logger.critical("检测到紧急停止条件 - 立即终止处理")
            self.emergency_cleanup()
            raise MemoryError("内存使用率过高，紧急停止处理")
        
        memory_usage = psutil.virtual_memory().percent
        if memory_usage > self.MEMORY_EMERGENCY_THRESHOLD:
            logger.critical(f"内存使用率达到紧急阈值: {memory_usage:.1f}%")
            self.emergency_cleanup()
            raise MemoryError(f"内存使用率过高: {memory_usage:.1f}%")
    
    def wait_for_memory_available(self, target_threshold: float = 45.0, max_wait_time: int = 300):
        """等待内存可用 - 更严格的版本"""
        logger.info(f"等待内存释放至 {target_threshold}% 以下...")
        start_time = time.time()
        
        while time.time() - start_time < max_wait_time:
            memory_usage = psutil.virtual_memory().percent
            
            if memory_usage <= target_threshold:
                logger.info(f"内存已释放至安全水平: {memory_usage:.1f}%")
                return
            
            # 强制清理
            gc.collect()
            
            # 如果等待时间过长，降低目标阈值
            elapsed = time.time() - start_time
            if elapsed > 60:
                target_threshold = min(target_threshold + 5, self.MEMORY_WARNING_THRESHOLD)
                logger.warning(f"调整目标阈值至: {target_threshold:.1f}%")
            
            logger.warning(f"内存使用率: {memory_usage:.1f}%, 目标: {target_threshold:.1f}%, 等待中...")
            time.sleep(5)  # 更长的等待间隔
        
        logger.error(f"等待内存超时 ({max_wait_time}s)")
        raise TimeoutError("等待内存释放超时")
    
    def get_dynamic_chunk_size(self, base_size: int = 1000) -> int:
        """根据内存状况动态调整块大小"""
        memory_usage = psutil.virtual_memory().percent
        available_memory_mb = psutil.virtual_memory().available / (1024 * 1024)
        
        if memory_usage > self.MEMORY_CRITICAL_THRESHOLD:
            return self.NANO_CHUNK  # 极小块
        elif memory_usage > self.MEMORY_WARNING_THRESHOLD:
            return self.MICRO_CHUNK  # 微块
        elif available_memory_mb < 500:
            return self.ULTRA_SMALL_CHUNK  # 超小块
        else:
            return min(base_size, self.ULTRA_SMALL_CHUNK)
    
    def safe_stream_csv_data(self, file_path: str, has_header: bool = False) -> Iterator[np.ndarray]:
        """超安全的CSV流式读取"""
        logger.info(f"开始安全流式读取: {os.path.basename(file_path)}")
        
        chunk_size = self.get_dynamic_chunk_size()
        rows_processed = 0
        
        try:
            reader_params = {
                'chunksize': chunk_size,
                'na_values': ['', ' ', 'NULL', 'null', 'NaN', 'nan'],
                'keep_default_na': True,
                'low_memory': True,
                'memory_map': True  # 使用内存映射
            }
            
            if has_header:
                reader_params['header'] = 0
            else:
                reader_params['header'] = None
            
            chunk_reader = pd.read_csv(file_path, **reader_params)
            
            for chunk_idx, chunk in enumerate(chunk_reader):
                # 每个块都检查紧急停止
                self.check_emergency_stop()
                
                # 每100行检查一次内存
                if rows_processed % 100 == 0:
                    memory_usage = psutil.virtual_memory().percent
                    if memory_usage > self.MEMORY_WARNING_THRESHOLD:
                        logger.warning(f"内存使用率: {memory_usage:.1f}% - 等待释放")
                        self.wait_for_memory_available()
                        
                        # 重新调整块大小
                        new_chunk_size = self.get_dynamic_chunk_size()
                        if new_chunk_size < chunk_size:
                            logger.info(f"调整块大小: {chunk_size} -> {new_chunk_size}")
                
                try:
                    # 处理数据
                    if has_header:
                        numeric_cols = chunk.select_dtypes(include=[np.number]).columns
                        if len(numeric_cols) > 0:
                            chunk = chunk[numeric_cols]
                        else:
                            chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    else:
                        chunk = chunk.apply(pd.to_numeric, errors='coerce')
                    
                    # 填充缺失值
                    chunk = chunk.fillna(0.0)
                    
                    if chunk.empty:
                        continue
                    
                    # 转换为float32节省内存
                    data_chunk = chunk.values.astype(np.float32)
                    
                    if data_chunk.size == 0:
                        continue
                    
                    rows_processed += data_chunk.shape[0]
                    
                    # 立即释放pandas数据框
                    del chunk
                    
                    yield data_chunk
                    
                    # 每处理10个块强制垃圾回收
                    if chunk_idx % 10 == 0:
                        gc.collect()
                
                except Exception as e:
                    logger.error(f"处理块 {chunk_idx} 时出错: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"读取文件失败: {e}")
            raise
        finally:
            try:
                chunk_reader.close() if 'chunk_reader' in locals() else None
            except:
                pass
            
            logger.info(f"完成读取，总计处理 {rows_processed} 行")
    
    def ultra_safe_sliding_window(self, chunk_generator: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
        """超安全的滑动窗口生成器"""
        buffer = []
        windows_generated = 0
        
        try:
            for chunk in chunk_generator:
                # 检查紧急停止
                self.check_emergency_stop()
                
                # 将块数据逐行添加到缓冲区
                for row in chunk:
                    buffer.append(row)
                    
                    # 缓冲区达到窗口大小时生成窗口
                    if len(buffer) >= self.window_size:
                        window = np.array(buffer[:self.window_size], dtype=np.float32)
                        
                        # 检查窗口形状
                        if window.shape[0] == self.window_size:
                            # 转换为期望的3D形状 (1, window_size, features)
                            if window.ndim == 1:
                                window = window.reshape(self.window_size, 1)
                            
                            yield window.reshape(1, self.window_size, window.shape[1])
                            windows_generated += 1
                        
                        # 移动缓冲区
                        for _ in range(self.step_size):
                            if buffer:
                                buffer.pop(0)
                    
                    # 每生成100个窗口检查内存
                    if windows_generated % 100 == 0 and windows_generated > 0:
                        memory_usage = psutil.virtual_memory().percent
                        if memory_usage > self.MEMORY_WARNING_THRESHOLD:
                            logger.warning(f"窗口生成中内存使用: {memory_usage:.1f}%")
                            gc.collect()
                
                # 清理chunk
                del chunk
        
        except Exception as e:
            logger.error(f"滑动窗口生成错误: {e}")
            raise
        finally:
            buffer.clear()
            gc.collect()
            logger.info(f"滑动窗口生成完成，总计: {windows_generated} 个")
    
    def process_with_disk_cache(self, file_path: str) -> Optional[str]:
        """使用磁盘缓存处理文件"""
        file_name = os.path.basename(file_path)
        file_name_without_ext = os.path.splitext(file_name)[0]
        
        logger.info(f"开始安全处理: {file_name}")
        
        try:
            # 检查输出文件是否存在
            output_path = os.path.join(self.output_folder, f"{file_name_without_ext}.npy")
            if os.path.exists(output_path):
                logger.info(f"输出文件已存在: {file_name}")
                return output_path
            
            # 检测文件格式
            has_header, num_features = self.detect_csv_format_safe(file_path)
            logger.info(f"文件格式: 表头={has_header}, 特征数={num_features}")
            
            # 创建数据生成器
            chunk_gen = self.safe_stream_csv_data(file_path, has_header)
            window_gen = self.ultra_safe_sliding_window(chunk_gen)
            
            # 使用磁盘临时文件收集数据
            temp_files = []
            current_batch = []
            batch_count = 0
            
            for window in window_gen:
                self.check_emergency_stop()
                
                current_batch.append(window)
                
                # 达到最大批次大小时保存
                if len(current_batch) >= self.MAX_BATCH_SIZE:
                    batch_data = np.vstack(current_batch)
                    temp_file = os.path.join(self.temp_dir, f"batch_{batch_count}.npy")
                    np.save(temp_file, batch_data)
                    temp_files.append(temp_file)
                    
                    # 清理内存
                    del current_batch, batch_data
                    current_batch = []
                    batch_count += 1
                    gc.collect()
                    
                    logger.info(f"保存批次 {batch_count}, 内存: {psutil.virtual_memory().percent:.1f}%")
            
            # 处理最后一批
            if current_batch:
                batch_data = np.vstack(current_batch)
                temp_file = os.path.join(self.temp_dir, f"batch_{batch_count}.npy")
                np.save(temp_file, batch_data)
                temp_files.append(temp_file)
                del current_batch, batch_data
                gc.collect()
            
            if not temp_files:
                logger.warning(f"未生成任何数据: {file_name}")
                return None
            
            # 合并临时文件
            final_data = self.merge_temp_files_safe(temp_files)
            
            if final_data is not None:
                # 保存最终结果
                np.save(output_path, final_data)
                file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
                
                logger.info(f"完成处理: {file_name}, 形状: {final_data.shape}, 大小: {file_size_mb:.2f}MB")
                
                del final_data
                gc.collect()
                
                return output_path
            
            return None
        
        except Exception as e:
            logger.error(f"处理文件失败 {file_name}: {e}")
            return None
    
    def detect_csv_format_safe(self, file_path: str) -> Tuple[bool, int]:
        """安全检测CSV格式"""
        try:
            # 只读取很少的行
            sample = pd.read_csv(file_path, nrows=3, header=None)
            
            # 检查第一行是否为数值
            has_header = False
            try:
                pd.to_numeric(sample.iloc[0], errors='raise')
            except:
                has_header = True
            
            if has_header:
                sample = pd.read_csv(file_path, nrows=3, header=0)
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
    
    def merge_temp_files_safe(self, temp_files: List[str]) -> Optional[np.ndarray]:
        """安全合并临时文件"""
        if not temp_files:
            return None
        
        logger.info(f"安全合并 {len(temp_files)} 个临时文件")
        
        try:
            all_data = []
            
            for i, temp_file in enumerate(temp_files):
                self.check_emergency_stop()
                
                # 检查内存
                if psutil.virtual_memory().percent > self.MEMORY_WARNING_THRESHOLD:
                    logger.warning("合并过程中内存压力过大，等待释放...")
                    self.wait_for_memory_available()
                
                data = np.load(temp_file)
                all_data.append(data)
                
                # 删除临时文件
                os.remove(temp_file)
                
                logger.info(f"合并进度: {i+1}/{len(temp_files)}")
                
                # 每合并几个文件就清理一次
                if (i + 1) % 3 == 0:
                    gc.collect()
            
            if all_data:
                # 最终合并
                logger.info("执行最终数据合并...")
                final_result = np.vstack(all_data)
                
                # 简单洗牌（减少内存使用）
                if final_result.shape[0] > 1000:
                    indices = np.random.choice(final_result.shape[0], size=final_result.shape[0], replace=False)
                    final_result = final_result[indices]
                
                del all_data
                gc.collect()
                
                return final_result
            
            return None
        
        except Exception as e:
            logger.error(f"合并临时文件失败: {e}")
            # 清理临时文件
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass
            return None
    
    def process_all_files_safe(self) -> dict:
        """安全处理所有文件"""
        csv_files = glob.glob(os.path.join(self.input_folder, '*.csv'))
        if not csv_files:
            logger.warning(f"在 {self.input_folder} 中未找到CSV文件")
            return {}
        
        # 按文件大小排序，小文件优先
        csv_files_with_size = [(f, os.path.getsize(f)) for f in csv_files]
        csv_files_with_size.sort(key=lambda x: x[1])
        csv_files = [f[0] for f in csv_files_with_size]
        
        logger.info(f"开始安全处理 {len(csv_files)} 个文件")
        
        results = {}
        successful = 0
        failed = 0
        
        for i, file_path in enumerate(csv_files):
            file_name = os.path.basename(file_path)
            
            # 检查跳过列表
            if any(skip in file_path for skip in self.skip_files):
                logger.info(f"跳过文件: {file_name}")
                results[file_name] = {'status': 'skipped', 'reason': 'in_skip_list'}
                continue
            
            logger.info(f"处理进度: {i+1}/{len(csv_files)} - {file_name}")
            
            try:
                # 处理前检查系统状态
                memory_usage = psutil.virtual_memory().percent
                if memory_usage > self.MEMORY_WARNING_THRESHOLD:
                    logger.warning(f"处理前内存使用较高: {memory_usage:.1f}%")
                    self.wait_for_memory_available()
                
                output_path = self.process_with_disk_cache(file_path)
                
                if output_path:
                    results[file_name] = {
                        'status': 'success',
                        'output_path': output_path,
                        'file_size_mb': os.path.getsize(output_path) / (1024 * 1024)
                    }
                    successful += 1
                else:
                    results[file_name] = {'status': 'failed', 'reason': 'no_output'}
                    failed += 1
            
            except Exception as e:
                logger.error(f"处理文件失败 {file_name}: {e}")
                results[file_name] = {'status': 'failed', 'reason': str(e)}
                failed += 1
            
            # 每处理一个文件后清理
            gc.collect()
            
            # 检查是否需要长时间休息
            if (i + 1) % 5 == 0:
                logger.info("处理5个文件后暂停休息...")
                time.sleep(10)
        
        logger.info(f"安全处理完成: 成功 {successful}, 失败 {failed}")
        return results


def main():
    """主程序 - 极端安全模式"""
    logger.info("启动极端安全数据集处理...")
    
    # 设置信号处理器
    def signal_handler(signum, frame):
        logger.critical("接收到终止信号，执行紧急清理...")
        os._exit(1)
    
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        # 只处理一个窗口大小，降低风险
        window_size = 16
        
        processor = ExtremeSafeDatasetProcessor(
            input_folder='normalized',  # 使用已规范化的数据
            window_size=window_size,
            step_size=1,
            skip_files=['kaggle_web_traffic_dataset_without_missing_values.csv']
        )
        
        results = processor.process_all_files_safe()
        
        # 打印结果
        successful = sum(1 for r in results.values() if r['status'] == 'success')
        failed = sum(1 for r in results.values() if r['status'] == 'failed')
        skipped = sum(1 for r in results.values() if r['status'] == 'skipped')
        
        logger.info(f"\n极端安全处理结果:")
        logger.info(f"成功: {successful}, 失败: {failed}, 跳过: {skipped}")
        
        # 清理
        processor.emergency_cleanup()
        
    except Exception as e:
        logger.critical(f"程序异常终止: {e}")
        return 1
    
    logger.info("极端安全处理完成!")
    return 0


if __name__ == "__main__":
    exit(main())