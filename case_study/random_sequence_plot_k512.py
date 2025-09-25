import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import pickle
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import euclidean_distances

def select_random_sequences(num_sequences=5):
    # 设置随机种子
    random.seed(42)
    np.random.seed(42)
    
    sequences_data = []
    
    # normalized文件夹路径
    normalized_dir = '../normalized/'
    
    # 获取所有CSV文件
    csv_files = [f for f in os.listdir(normalized_dir) if f.endswith('.csv')]
    
    if not csv_files:
        raise ValueError("No CSV files found in normalized directory")
    
    print(f"Generating {num_sequences} random sequences...")
    
    for seq_idx in range(num_sequences):
        print(f"\n=== Generating sequence {seq_idx + 1} ===")
        
        # 为每个序列尝试不同的随机种子，确保多样性
        current_seed = 42 + seq_idx * 10
        random.seed(current_seed)
        np.random.seed(current_seed)
        
        attempts = 0
        max_attempts = len(csv_files)
        
        while attempts < max_attempts:
            # 随机选择一个文件
            selected_file = random.choice(csv_files)
            file_path = os.path.join(normalized_dir, selected_file)
            
            print(f"Trying file: {selected_file}")
            
            try:
                # 读取数据
                data = pd.read_csv(file_path, header=None)
                
                # 如果是多列数据，随机选择一列
                if data.shape[1] > 1:
                    column_idx = random.randint(0, data.shape[1] - 1)
                    series = data.iloc[:, column_idx].values
                    print(f"Selected column {column_idx} from multi-column data")
                else:
                    column_idx = 0
                    series = data.values.flatten()
                
                print(f"Data shape: {data.shape}, Series length: {len(series)}")
                
                # 检查数据长度是否足够
                if len(series) >= 512:
                    # 随机选择起始位置
                    max_start = len(series) - 512
                    start_idx = random.randint(0, max_start)
                    
                    # 提取512长度的序列
                    sequence = series[start_idx:start_idx + 512]
                    
                    print(f"Selected sequence from index {start_idx} to {start_idx + 512}")
                    
                    # 保存序列信息
                    sequences_data.append({
                        'sequence': sequence,
                        'filename': selected_file,
                        'start_idx': start_idx,
                        'column_idx': column_idx
                    })
                    break  # 成功找到一个序列，跳出循环
                    
                else:
                    print(f"Data length ({len(series)}) is less than 512, trying another file...")
                    attempts += 1
                    
            except Exception as e:
                print(f"Error reading {selected_file}: {e}")
                attempts += 1
        
        if len(sequences_data) <= seq_idx:
            print(f"Warning: Could not find suitable data for sequence {seq_idx + 1}")
    
    if len(sequences_data) == 0:
        raise ValueError("No suitable data files found with length >= 512")
    
    print(f"\nSuccessfully generated {len(sequences_data)} sequences")
    return sequences_data

def create_windows(sequence, window_size=32, step_size=32):
    """
    将序列划分为窗口
    
    参数:
        sequence: 输入序列
        window_size: 窗口大小
        step_size: 步长
    
    返回:
        windows: 窗口列表
    """
    windows = []
    for i in range(0, len(sequence) - window_size + 1, step_size):
        window = sequence[i:i + window_size]
        windows.append(window)
    
    print(f"Created {len(windows)} windows of size {window_size} with step {step_size}")
    return windows

def load_kmeans_model(model_path='../kmeans_models_32/kmeans_k512.pkl'):
    """加载K-means模型 - 修改为K=512"""
    try:
        with open(model_path, 'rb') as f:
            kmeans = pickle.load(f)
        print(f"Successfully loaded K-means model from {model_path}")
        return kmeans
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None

def load_cluster_statistics(stats_path='cluster_pattern_stats.pkl'):
    """加载聚类统计信息 - 使用通用的统计信息文件"""
    try:
        with open(stats_path, 'rb') as f:
            stats_data = pickle.load(f)
        print(f"Successfully loaded cluster statistics from {stats_path}")
        return stats_data['cluster_stats']
    except Exception as e:
        print(f"Error loading cluster statistics: {e}")
        # 对于K=512，如果没有对应的统计信息文件，返回None，图表将只显示基础聚类结果
        print("Warning: Cluster statistics not available for K=512, will display basic clustering only")
        return None

def load_training_data_for_knn(results_path='clustering_results.pkl', sample_size=1000):
    """加载训练数据用于KNN分类 (采样以减少内存使用)"""
    try:
        print(f"Loading training data for KNN from {results_path}...")
        with open(results_path, 'rb') as f:
            results = pickle.load(f)
        
        # 获取聚类标签
        cluster_labels = results['analysis_results']['cluster_labels']
        dataset_info = results['dataset_info']
        
        print(f"Found {len(cluster_labels)} total labeled samples")
        
        # 为了内存效率，我们只采样一部分数据作为训练集
        total_samples = len(cluster_labels)
        if total_samples > sample_size:
            # 分层采样，确保每个聚类都有代表
            unique_labels = np.unique(cluster_labels)
            samples_per_cluster = max(10, sample_size // len(unique_labels))
            
            sampled_indices = []
            for label in unique_labels:
                label_indices = np.where(cluster_labels == label)[0]
                if len(label_indices) > samples_per_cluster:
                    sampled = np.random.choice(label_indices, samples_per_cluster, replace=False)
                else:
                    sampled = label_indices
                sampled_indices.extend(sampled)
            
            sampled_indices = np.array(sampled_indices)
            np.random.shuffle(sampled_indices)  # 随机打乱
        else:
            sampled_indices = np.arange(total_samples)
        
        print(f"Selected {len(sampled_indices)} samples for KNN training")
        return sampled_indices, cluster_labels[sampled_indices]
        
    except Exception as e:
        print(f"Error loading training data: {e}")
        return None, None

def create_synthetic_training_data(kmeans_model, samples_per_cluster=50, noise_level=0.1):
    """基于K-means聚类中心创建合成训练数据用于KNN"""
    if kmeans_model is None:
        return None, None
    
    try:
        cluster_centers = kmeans_model.cluster_centers_
        n_clusters = cluster_centers.shape[0]
        
        print(f"Creating synthetic training data with {samples_per_cluster} samples per cluster...")
        
        training_features = []
        training_labels = []
        
        # 为每个聚类中心生成样本
        for cluster_id in range(n_clusters):
            center = cluster_centers[cluster_id]
            
            # 生成该聚类的多个样本（添加噪声）
            for _ in range(samples_per_cluster):
                # 添加高斯噪声
                noise = np.random.normal(0, noise_level * np.std(center), center.shape)
                sample = center + noise
                
                training_features.append(sample)
                training_labels.append(cluster_id)
        
        training_features = np.array(training_features)
        training_labels = np.array(training_labels)
        
        print(f"Generated {len(training_features)} synthetic training samples")
        return training_features, training_labels
        
    except Exception as e:
        print(f"Error creating synthetic training data: {e}")
        return None, None

def predict_clusters_with_knn(windows, kmeans_model, k_neighbors=71):
    """使用KNN分类器预测聚类标签"""
    try:
        # 准备窗口数据
        window_data = np.array([window.flatten().astype(np.float64) for window in windows])
        print(f"Window data shape: {window_data.shape}")
        
        # 创建合成训练数据
        training_features, training_labels = create_synthetic_training_data(kmeans_model)
        
        if training_features is None:
            return None
        
        # 训练KNN分类器
        print(f"Training KNN classifier with k={k_neighbors}...")
        knn = KNeighborsClassifier(n_neighbors=k_neighbors, metric='euclidean')
        knn.fit(training_features, training_labels)
        
        # 预测聚类标签
        cluster_labels = knn.predict(window_data)
        
        # 获取预测概率（置信度）
        probabilities = knn.predict_proba(window_data)
        max_probs = np.max(probabilities, axis=1)
        
        print(f"KNN predicted cluster labels: {cluster_labels}")
        print(f"Prediction confidence: {max_probs}")
        
        return cluster_labels, max_probs
        
    except Exception as e:
        print(f"Error in KNN prediction: {e}")
        return None

def predict_clusters_for_windows(windows, kmeans_model, use_knn=True):
    """为窗口数据预测聚类标签 (支持KNN和K-means方法)"""
    if kmeans_model is None:
        return None
    
    # 首先尝试KNN方法
    if use_knn:
        print("Using KNN classification method...")
        knn_result = predict_clusters_with_knn(windows, kmeans_model)
        if knn_result is not None and len(knn_result) == 2:
            cluster_labels, confidence = knn_result
            return cluster_labels, confidence
        elif knn_result is not None:
            # 兼容旧版本，只返回了cluster_labels
            return knn_result, None
        else:
            print("KNN failed, falling back to K-means methods...")
    
    try:
        # 尝试使用 K-means 模型预测
        window_data = []
        for window in windows:
            if window.ndim > 1:
                window_flat = window.flatten()
            else:
                window_flat = window
            window_data.append(window_flat.astype(np.float64))
        
        window_data = np.array(window_data, dtype=np.float64)
        print(f"Window data shape: {window_data.shape}, dtype: {window_data.dtype}")
        
        cluster_labels = kmeans_model.predict(window_data)
        print(f"K-means predicted cluster labels: {cluster_labels}")
        return cluster_labels, None
        
    except Exception as e:
        print(f"Error in K-means prediction: {e}")
        
        # 备用方案：使用聚类中心计算距离
        try:
            print("Trying distance-based method...")
            cluster_centers = kmeans_model.cluster_centers_
            
            window_data = np.array([window.flatten().astype(np.float64) for window in windows])
            
            # 计算每个窗口到所有聚类中心的距离
            distances = euclidean_distances(window_data, cluster_centers)
            
            # 分配到最近的聚类中心
            cluster_labels = np.argmin(distances, axis=1)
            print(f"Distance-based prediction cluster labels: {cluster_labels}")
            return cluster_labels, None
            
        except Exception as e2:
            print(f"All methods failed: {e2}")
            print("Continuing without clustering information...")
            return None

def plot_single_sequence(ax, sequence, windows, cluster_labels, confidence_scores, 
                        cluster_stats, filename, start_idx, column_idx, seq_num):
    """绘制单个序列的分析图 - K=512版本"""
    
    # 用不同颜色标记每个窗口
    colors = plt.cm.tab20(np.linspace(0, 1, len(windows)))
    
    # 先添加背景色块区分窗口
    y_min, y_max = np.min(sequence), np.max(sequence)
    y_range = y_max - y_min
    y_padding = y_range * 0.1
    
    for i, window in enumerate(windows):
        start_pos = i * 32
        end_pos = start_pos + 32
        # 添加轻微的背景色块
        ax.axvspan(start_pos, end_pos, alpha=0.1, color=colors[i])
    
    # 绘制原始序列（浅色）
    ax.plot(sequence, linewidth=1.5, color='gray', alpha=0.4, label='Original Sequence', zorder=1)
    
    # 用不同颜色和粗线标记每个窗口，并添加聚类信息
    for i, window in enumerate(windows):
        start_pos = i * 32
        end_pos = start_pos + 32
        time_steps_global = range(start_pos, end_pos)
        
        # 绘制原始窗口
        ax.plot(time_steps_global, window, 
                linewidth=3.5, color=colors[i], alpha=0.9, zorder=2)
        
        # 为K=512添加简化的统计信息 - 计算当前窗口内所有同聚类样本的统计信息
        if cluster_labels is not None:
            cluster_id = cluster_labels[i]
            
            # 计算当前窗口的简单统计信息（基于窗口数据本身）
            window_mean = np.mean(window)
            window_median = np.median(window)
            window_std = np.std(window)
            
            # 创建简化的统计曲线（基于当前窗口的中心趋势）
            mean_line = np.full_like(window, window_mean)
            median_line = np.full_like(window, window_median)
            lower_line = np.full_like(window, window_mean - window_std)
            upper_line = np.full_like(window, window_mean + window_std)
            
            # 绘制简化的统计信息（只在第一个窗口显示图例）
            ax.plot(time_steps_global, mean_line, 
                   linewidth=1.5, color='red', linestyle='--', alpha=0.6, zorder=3,
                   label='Window Mean' if i == 0 else '')
            
            ax.plot(time_steps_global, median_line, 
                   linewidth=1.5, color='blue', linestyle=':', alpha=0.6, zorder=3,
                   label='Window Median' if i == 0 else '')
            
            # 添加简化的置信区间
            ax.fill_between(time_steps_global, lower_line, upper_line, 
                           alpha=0.05, color='gray', zorder=1,
                           label='±1 STD (window)' if i == 0 else '')
    
    # 添加超明显的垂直线标记窗口边界
    for i in range(len(windows) + 1):
        x_pos = i * 32
        ax.axvline(x=x_pos, color='black', linestyle='-', alpha=1.0, linewidth=3, zorder=4)
        # 添加白色阴影效果
        ax.axvline(x=x_pos-1, color='white', linestyle='-', alpha=0.8, linewidth=1, zorder=3)
        ax.axvline(x=x_pos+1, color='white', linestyle='-', alpha=0.8, linewidth=1, zorder=3)
    
    # 添加聚类信息标注（只显示聚类ID和置信度）
    for i in range(len(windows)):
        mid_pos = i * 32 + 16  # 窗口中点位置
        
        # 显示聚类ID和置信度
        if cluster_labels is not None:
            cluster_id = cluster_labels[i]
            label_text = f'Cluster {cluster_id}'
            
            # 添加置信度
            if confidence_scores is not None:
                confidence = confidence_scores[i]
                label_text += f'\nConf: {confidence:.3f}'
            
            # 在图的顶部添加聚类信息
            ax.text(mid_pos, y_max + y_padding * 0.3, label_text, 
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.9, edgecolor='black'))
    
    # 设置标题和标签
    ax.set_title(f'Sequence {seq_num}: {filename} (Col:{column_idx}, Start:{start_idx}) [K=512]', 
                fontsize=12, fontweight='bold', pad=15)
    ax.set_ylabel('Value', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 设置坐标轴范围和刻度
    ax.set_xlim(-5, len(sequence) + 5)
    ax.set_ylim(y_min - y_padding, y_max + y_padding * 0.5)
    
    # 设置x轴刻度以显示窗口边界
    window_ticks = [i * 32 for i in range(len(windows) + 1)]
    ax.set_xticks(window_ticks)
    ax.set_xticklabels([f'{tick}' for tick in window_ticks], fontsize=8)
    
    # 只在最后一个子图显示x标签
    if seq_num == 5:
        ax.set_xlabel('Time Steps', fontsize=10)

def create_comprehensive_plot(sequences_data, output_path='random_sequences_analysis_k512.pdf'):
    """
    创建5个时间序列的综合分析图，垂直排列 (包含K-means聚类分析) - K=512版本
    """
    print(f"Creating comprehensive analysis plots for {len(sequences_data)} sequences...")
    
    # 分离文件名和扩展名
    base_name = output_path.replace('.pdf', '')
    
    # 加载聚类模型和统计信息
    kmeans_model = load_kmeans_model('../kmeans_models_32/kmeans_k512.pkl')  # 改为K=512
    cluster_stats = load_cluster_statistics()  # 使用K=512的统计信息
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 确保我们有5个序列
    num_sequences = min(len(sequences_data), 5)
    print(f"Will plot {num_sequences} sequences in the PDF")
    
    # 创建5个子图垂直排列的综合分析图
    with PdfPages(f'{base_name}.pdf') as pdf:
        # 创建5行1列的子图布局
        fig, axes = plt.subplots(5, 1, figsize=(18, 18))
        # 删除大的标题 - 保持简洁
        # fig.suptitle('Five Random Time Series with KNN Clustering Analysis', 
        #             fontsize=18, fontweight='bold', y=0.99)
        
        # 为每个序列创建分析图
        print(f"Processing {num_sequences} sequences for plotting...")
        for seq_idx in range(5):
            ax = axes[seq_idx]
            
            if seq_idx < num_sequences:
                seq_data = sequences_data[seq_idx]
                print(f"Plotting sequence {seq_idx+1}...")
                
                sequence = seq_data['sequence']
                filename = seq_data['filename']
                start_idx = seq_data['start_idx']
                column_idx = seq_data['column_idx']
                
                # 创建窗口
                windows = create_windows(sequence, window_size=32, step_size=32)
                print(f"Sequence {seq_idx+1}: Created {len(windows)} windows")
                
                # 预测聚类标签和置信度
                prediction_result = predict_clusters_for_windows(windows, kmeans_model)
                if prediction_result is not None and len(prediction_result) == 2:
                    cluster_labels, confidence_scores = prediction_result
                else:
                    cluster_labels = prediction_result
                    confidence_scores = None
                
                # 绘制这个序列的分析图
                plot_single_sequence(ax, sequence, windows, cluster_labels, confidence_scores, 
                                    cluster_stats, filename, start_idx, column_idx, seq_idx+1)
                print(f"Successfully plotted sequence {seq_idx+1}")
            else:
                # 空序列，显示占位符
                ax.text(0.5, 0.5, f'Sequence {seq_idx+1}: No Data', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=16, color='red', fontweight='bold')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(f'Sequence {seq_idx+1}: No Data Available', fontsize=14)
                print(f"Added placeholder for sequence {seq_idx+1}")
        
        # 创建统一图例在左上角 - 增大字体，垂直排列
        print("Adding legend to the overall figure...")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper left', fontsize=16, ncol=1, 
                  bbox_to_anchor=(0.015, 0.995), frameon=True, fancybox=True, shadow=True)
        
        # 调整布局并保存 - 为legend留出更多空间
        print("Adjusting layout and saving PDF...")
        plt.tight_layout(rect=[0, 0.01, 1, 0.98])
        pdf.savefig(fig, bbox_inches='tight', dpi=200, facecolor='white')
        print("PDF page saved successfully")
        
        plt.close(fig)
    
    print(f"Analysis saved to: {base_name}.pdf")
    print(f"Final check - plotted {num_sequences} actual sequences with {5-num_sequences} placeholders")

if __name__ == "__main__":
    try:
        # 生成5个随机序列
        sequences_data = select_random_sequences(num_sequences=5)
        
        # 创建综合分析图并保存为PDF
        create_comprehensive_plot(sequences_data)
        
        print(f"\n=== Analysis Complete ===")
        print(f"Generated {len(sequences_data)} random sequences")
        for i, seq_data in enumerate(sequences_data):
            print(f"Sequence {i+1}: {seq_data['filename']} (Col:{seq_data['column_idx']}, Start:{seq_data['start_idx']})")
        print(f"Output saved to: random_sequences_analysis_k512.pdf")
        
    except Exception as e:
        print(f"Error: {e}")