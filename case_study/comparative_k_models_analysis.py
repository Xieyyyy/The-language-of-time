import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import pickle
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import euclidean_distances

def select_random_sequences(num_sequences=5, seed=42):
    """生成随机时间序列数据"""
    random.seed(seed)
    np.random.seed(seed)
    
    sequences_data = []
    normalized_dir = '../normalized/'
    
    csv_files = [f for f in os.listdir(normalized_dir) if f.endswith('.csv')]
    
    if not csv_files:
        raise ValueError("No CSV files found in normalized directory")
    
    print(f"Generating {num_sequences} random sequences...")
    
    for seq_idx in range(num_sequences):
        print(f"\n=== Generating sequence {seq_idx + 1} ===")
        
        current_seed = seed + seq_idx * 10
        random.seed(current_seed)
        np.random.seed(current_seed)
        
        attempts = 0
        max_attempts = len(csv_files)
        
        while attempts < max_attempts:
            selected_file = random.choice(csv_files)
            file_path = os.path.join(normalized_dir, selected_file)
            
            print(f"Trying file: {selected_file}")
            
            try:
                data = pd.read_csv(file_path, header=None)
                
                if data.shape[1] > 1:
                    column_idx = random.randint(0, data.shape[1] - 1)
                    series = data.iloc[:, column_idx].values
                    print(f"Selected column {column_idx} from multi-column data")
                else:
                    column_idx = 0
                    series = data.values.flatten()
                
                print(f"Data shape: {data.shape}, Series length: {len(series)}")
                
                if len(series) >= 512:
                    max_start = len(series) - 512
                    start_idx = random.randint(0, max_start)
                    
                    sequence = series[start_idx:start_idx + 512]
                    
                    print(f"Selected sequence from index {start_idx} to {start_idx + 512}")
                    
                    sequences_data.append({
                        'sequence': sequence,
                        'filename': selected_file,
                        'start_idx': start_idx,
                        'column_idx': column_idx
                    })
                    break
                    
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
    """将序列划分为窗口"""
    windows = []
    for i in range(0, len(sequence) - window_size + 1, step_size):
        window = sequence[i:i + window_size]
        windows.append(window)
    
    print(f"Created {len(windows)} windows of size {window_size} with step {step_size}")
    return windows

def load_kmeans_model(model_path):
    """加载K-means模型"""
    try:
        with open(model_path, 'rb') as f:
            kmeans = pickle.load(f)
        print(f"Successfully loaded K-means model from {model_path}")
        return kmeans
    except Exception as e:
        print(f"Error loading K-means model: {e}")
        return None

def predict_clusters_with_knn(windows, kmeans_model, k_neighbors=71):
    """使用KNN分类器预测聚类标签"""
    try:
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
        probabilities = knn.predict_proba(window_data)
        max_probs = np.max(probabilities, axis=1)
        
        print(f"KNN predicted cluster labels: {cluster_labels}")
        print(f"Prediction confidence: {max_probs}")
        
        return cluster_labels, max_probs
        
    except Exception as e:
        print(f"Error in KNN prediction: {e}")
        return None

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
        
        for cluster_id in range(n_clusters):
            center = cluster_centers[cluster_id]
            
            for _ in range(samples_per_cluster):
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
            return knn_result, None
        else:
            print("KNN failed, falling back to K-means methods...")
    
    try:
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
            
            distances = euclidean_distances(window_data, cluster_centers)
            cluster_labels = np.argmin(distances, axis=1)
            print(f"Distance-based prediction cluster labels: {cluster_labels}")
            return cluster_labels, None
            
        except Exception as e2:
            print(f"All methods failed: {e2}")
            print("Continuing without clustering information...")
            return None

def plot_sequence_comparison(ax, sequence, windows, cluster_labels_k32, cluster_labels_k512, 
                           confidence_k32, confidence_k512, filename, start_idx, column_idx, seq_num):
    """绘制单个序列的对比分析图"""
    
    # 使用不同颜色方案区分K=32和K=512
    colors_k32 = plt.cm.Set3(np.linspace(0, 1, max(cluster_labels_k32) + 1 if cluster_labels_k32 is not None else 16))
    colors_k512 = plt.cm.tab20(np.linspace(0, 1, max(cluster_labels_k512) + 1 if cluster_labels_k512 is not None else 16))
    
    # 先绘制原始序列（浅色背景）
    ax.plot(sequence, linewidth=1.5, color='lightgray', alpha=0.6, label='Original Sequence', zorder=1)
    
    y_min, y_max = np.min(sequence), np.max(sequence)
    y_range = y_max - y_min
    y_padding = y_range * 0.1
    
    # 绘制K=32的聚类结果（上半部分）
    for i, window in enumerate(windows):
        start_pos = i * 32
        end_pos = start_pos + 32
        time_steps_global = range(start_pos, end_pos)
        
        if cluster_labels_k32 is not None:
            cluster_id = cluster_labels_k32[i]
            color = colors_k32[cluster_id % len(colors_k32)]
            
            # 绘制窗口，位置稍微上移
            offset = y_range * 0.15
            ax.plot(time_steps_global, window + offset, 
                   linewidth=2.5, color=color, alpha=0.8, zorder=3)
    
    # 绘制K=512的聚类结果（下半部分）
    for i, window in enumerate(windows):
        start_pos = i * 32
        end_pos = start_pos + 32
        time_steps_global = range(start_pos, end_pos)
        
        if cluster_labels_k512 is not None:
            cluster_id = cluster_labels_k512[i]
            color = colors_k512[cluster_id % len(colors_k512)]
            
            # 绘制窗口，位置稍微下移
            offset = -y_range * 0.15
            ax.plot(time_steps_global, window + offset, 
                   linewidth=2.5, color=color, alpha=0.8, zorder=3)
    
    # 添加窗口边界线
    for i in range(len(windows) + 1):
        x_pos = i * 32
        ax.axvline(x=x_pos, color='black', linestyle='-', alpha=0.7, linewidth=1.5, zorder=4)
    
    # 添加聚类信息标注
    for i in range(len(windows)):
        mid_pos = i * 32 + 16
        
        # K=32的标签（上方）
        if cluster_labels_k32 is not None:
            cluster_id_k32 = cluster_labels_k32[i]
            conf_k32 = confidence_k32[i] if confidence_k32 is not None else 0
            label_k32 = f'K32: C{cluster_id_k32}({conf_k32:.2f})'
            
            ax.text(mid_pos, y_max + y_padding * 0.6, label_k32, 
                   ha='center', va='bottom', fontsize=7, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='lightblue', alpha=0.8, edgecolor='blue'))
        
        # K=512的标签（下方）
        if cluster_labels_k512 is not None:
            cluster_id_k512 = cluster_labels_k512[i]
            conf_k512 = confidence_k512[i] if confidence_k512 is not None else 0
            label_k512 = f'K512: C{cluster_id_k512}({conf_k512:.2f})'
            
            ax.text(mid_pos, y_min - y_padding * 0.6, label_k512, 
                   ha='center', va='top', fontsize=7, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='lightcoral', alpha=0.8, edgecolor='red'))
    
    # 添加图例说明
    ax.text(0.02, 0.98, 'K=32 (Upper)', transform=ax.transAxes, 
           ha='left', va='top', fontsize=9, fontweight='bold', color='blue',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))
    
    ax.text(0.02, 0.02, 'K=512 (Lower)', transform=ax.transAxes, 
           ha='left', va='bottom', fontsize=9, fontweight='bold', color='red',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.8))
    
    # 设置标题和标签
    ax.set_title(f'Sequence {seq_num}: {filename} (Col:{column_idx}, Start:{start_idx})', 
                fontsize=11, fontweight='bold', pad=15)
    ax.set_ylabel('Value', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # 设置坐标轴范围
    ax.set_xlim(-5, len(sequence) + 5)
    ax.set_ylim(y_min - y_padding * 0.8, y_max + y_padding * 0.8)
    
    # 设置x轴刻度
    window_ticks = [i * 32 for i in range(len(windows) + 1)]
    ax.set_xticks(window_ticks)
    ax.set_xticklabels([f'{tick}' for tick in window_ticks], fontsize=7)
    
    if seq_num == 5:
        ax.set_xlabel('Time Steps', fontsize=9)

def create_comparative_analysis(sequences_data, output_path='comparative_k32_k512_analysis.pdf'):
    """创建K=32和K=512的对比分析图"""
    print(f"Creating comparative analysis for K=32 vs K=512...")
    
    # 加载两个不同的K-means模型
    kmeans_model_k32 = load_kmeans_model('../kmeans_models_32/kmeans_k32.pkl')
    kmeans_model_k512 = load_kmeans_model('../kmeans_models_32/kmeans_k512.pkl')
    
    if kmeans_model_k32 is None or kmeans_model_k512 is None:
        print("Error: Could not load one or both K-means models")
        return
    
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    num_sequences = min(len(sequences_data), 5)
    print(f"Will plot {num_sequences} sequences for comparison")
    
    with PdfPages(output_path) as pdf:
        fig, axes = plt.subplots(5, 1, figsize=(18, 18))
        
        fig.suptitle('Comparative Analysis: K=32 vs K=512 Clustering', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        print(f"Processing {num_sequences} sequences for comparison...")
        for seq_idx in range(5):
            ax = axes[seq_idx]
            
            if seq_idx < num_sequences:
                seq_data = sequences_data[seq_idx]
                print(f"Comparing sequence {seq_idx+1}...")
                
                sequence = seq_data['sequence']
                filename = seq_data['filename']
                start_idx = seq_data['start_idx']
                column_idx = seq_data['column_idx']
                
                # 创建窗口
                windows = create_windows(sequence, window_size=32, step_size=32)
                print(f"Sequence {seq_idx+1}: Created {len(windows)} windows")
                
                # 用K=32模型预测
                prediction_k32 = predict_clusters_for_windows(windows, kmeans_model_k32)
                if prediction_k32 is not None and len(prediction_k32) == 2:
                    cluster_labels_k32, confidence_k32 = prediction_k32
                else:
                    cluster_labels_k32 = prediction_k32
                    confidence_k32 = None
                
                # 用K=512模型预测
                prediction_k512 = predict_clusters_for_windows(windows, kmeans_model_k512)
                if prediction_k512 is not None and len(prediction_k512) == 2:
                    cluster_labels_k512, confidence_k512 = prediction_k512
                else:
                    cluster_labels_k512 = prediction_k512
                    confidence_k512 = None
                
                # 绘制对比图
                plot_sequence_comparison(ax, sequence, windows, cluster_labels_k32, cluster_labels_k512, 
                                       confidence_k32, confidence_k512, filename, start_idx, column_idx, seq_idx+1)
                print(f"Successfully compared sequence {seq_idx+1}")
            else:
                # 空序列占位符
                ax.text(0.5, 0.5, f'Sequence {seq_idx+1}: No Data', 
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=16, color='red', fontweight='bold')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(f'Sequence {seq_idx+1}: No Data Available', fontsize=14)
                print(f"Added placeholder for sequence {seq_idx+1}")
        
        # 添加整体图例
        print("Adding overall legend...")
        fig.text(0.02, 0.98, 'Blue: K=32 clustering (upper offset)', 
                fontsize=10, fontweight='bold', color='blue',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))
        fig.text(0.02, 0.95, 'Red: K=512 clustering (lower offset)', 
                fontsize=10, fontweight='bold', color='red',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.8))
        
        # 调整布局并保存
        print("Adjusting layout and saving PDF...")
        plt.tight_layout(rect=[0, 0.01, 1, 0.96])
        pdf.savefig(fig, bbox_inches='tight', dpi=200, facecolor='white')
        print("PDF saved successfully")
        
        plt.close(fig)
    
    print(f"Comparative analysis saved to: {output_path}")
    print(f"Final check - compared {num_sequences} actual sequences")

if __name__ == "__main__":
    try:
        # 生成同一组随机序列（使用固定种子确保可重复性）
        sequences_data = select_random_sequences(num_sequences=5, seed=42)
        
        # 创建对比分析图
        create_comparative_analysis(sequences_data)
        
        print(f"\n=== Comparative Analysis Complete ===")
        print(f"Generated {len(sequences_data)} random sequences")
        for i, seq_data in enumerate(sequences_data):
            print(f"Sequence {i+1}: {seq_data['filename']} (Col:{seq_data['column_idx']}, Start:{seq_data['start_idx']})")
        print(f"Output saved to: comparative_k32_k512_analysis.pdf")
        
    except Exception as e:
        print(f"Error: {e}")