import os
import numpy as np
import pickle
import random
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from tqdm import tqdm
from math import log
from scipy.stats import gaussian_kde

def calculate_top_k_slope_conformity(sorted_counts, k_param=10):
    """计算Top-K Slope Conformity（高频部分斜率接近理想值程度）"""
    if len(sorted_counts) < k_param + 1:
        return 0
    
    # 取前k个点计算斜率
    top_ranks = np.arange(1, k_param + 1)
    top_log_ranks = np.log(top_ranks)
    top_log_counts = np.log(sorted_counts[:k_param])
    
    # 线性拟合计算斜率
    slope = np.polyfit(top_log_ranks, top_log_counts, 1)[0]
    
    # 计算与理想值-1的接近程度
    return 1 - abs(slope + 1)  # 越接近1越好

def calculate_overall_zipf_conformity(sorted_counts):
    """计算Overall Zipf Conformity（整体 Zipf 拟合程度）"""
    ranks = np.arange(1, len(sorted_counts) + 1)
    log_ranks = np.log(ranks)
    log_counts = np.log(sorted_counts)
    
    # 线性拟合
    slope, intercept = np.polyfit(log_ranks, log_counts, 1)
    
    # 计算拟合度R²
    predicted = slope * log_ranks + intercept
    ss_res = np.sum((log_counts - predicted) ** 2)
    ss_tot = np.sum((log_counts - np.mean(log_counts)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return r_squared

def calculate_information_entropy(cluster_counts):
    """计算Information Entropy（归一化的信息熵，越高越均匀）"""
    # 计算概率分布
    total = np.sum(cluster_counts)
    if total == 0:
        return 0
    
    probabilities = cluster_counts / total
    # 过滤掉概率为0的项
    probabilities = probabilities[probabilities > 0]
    
    # 计算信息熵
    entropy = -np.sum(probabilities * np.log(probabilities))
    
    # 归一化（最大熵为log(n)，其中n为类别数）
    max_entropy = log(len(cluster_counts))
    if max_entropy == 0:
        return 0
    
    return entropy / max_entropy

def calculate_heavy_tail_feature(sorted_counts, threshold=0.8):
    """计算Heavy Tail Feature（长尾显著性）"""
    total = np.sum(sorted_counts)
    if total == 0:
        return 0
    
    cumulative_sum = 0
    tail_start_index = 0
    
    # 找到累积占比达到threshold的位置
    for i, count in enumerate(sorted_counts):
        cumulative_sum += count
        if cumulative_sum / total >= threshold:
            tail_start_index = i
            break
    
    # 计算尾部占总数量的比例
    tail_ratio = (len(sorted_counts) - tail_start_index) / len(sorted_counts)
    return tail_ratio

def calculate_distribution_uniformity(cluster_counts):
    """计算Distribution Uniformity（整体分布均匀性）"""
    if len(cluster_counts) == 0:
        return 0
    
    # 计算均值
    mean_count = np.mean(cluster_counts)
    if mean_count == 0:
        return 0
    
    # 计算变异系数的倒数作为均匀性指标（变异系数越小越均匀）
    std_count = np.std(cluster_counts)
    coefficient_variation = std_count / mean_count
    
    # 转换为均匀性指标（0-1之间，越大越均匀）
    return 1 / (1 + coefficient_variation)

def calculate_gini_coefficient(cluster_counts):
    """计算Gini系数（衡量不均衡程度）"""
    if len(cluster_counts) == 0:
        return 0
    
    # 对数组进行排序
    sorted_counts = np.sort(cluster_counts)
    n = len(sorted_counts)
    
    # 计算累积占比
    cum_counts = np.cumsum(sorted_counts)
    cum_population = np.arange(1, n + 1) / n
    cum_resources = cum_counts / cum_counts[-1] if cum_counts[-1] != 0 else np.zeros_like(cum_counts)
    
    # 计算Gini系数（使用面积计算方法）
    a = 0.5 - np.trapz(cum_resources, cum_population)
    gini = 2 * a
    
    return gini

def process_combined_data_various_k():
    # 设置路径
    patched_datasets_path = os.path.join(os.getcwd(), "patched_datasets_32")
    output_path = os.path.join(os.getcwd(), "quasi-language")
    
    # 确保输出路径存在
    os.makedirs(output_path, exist_ok=True)
    
    # 获取所有数据集文件
    dataset_files = [f for f in os.listdir(patched_datasets_path) if f.endswith('.npy')]
    
    # 定义要测试的k值
    k_values = [16, 32, 64, 128, 256]
    
    # 收集所有数据集的数据
    all_flattened_data = []
    
    print("Loading and combining data from all datasets...")
    for dataset_file in tqdm(dataset_files, desc="Loading datasets"):
        dataset_path = os.path.join(patched_datasets_path, dataset_file)
        
        # 加载数据集
        data = np.load(dataset_path)
        
        # 随机抽取数据（每个数据集最多抽取30000条）
        if len(data) > 30000:
            sampled_indices = random.sample(range(len(data)), 30000)
            sampled_data = data[sampled_indices]
        else:
            sampled_data = data
        
        # 将3维数据展平为2维 (样本数, 特征数)
        if len(sampled_data.shape) == 3:
            # 展平最后两个维度
            flattened_data = sampled_data.reshape(sampled_data.shape[0], -1)
        else:
            flattened_data = sampled_data
            
        all_flattened_data.append(flattened_data)
    
    # 合并所有数据
    combined_data = np.vstack(all_flattened_data)
    print(f"Combined data shape: {combined_data.shape}")
    
    # 对每个k值进行聚类
    results = {}
    for k in tqdm(k_values, desc="Clustering with different k values"):
        # 训练KMeans模型
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(combined_data)
        
        # 计算cluster分布
        cluster_counts = np.bincount(cluster_labels, minlength=k)
        
        # 保存结果
        results[k] = {
            'cluster_labels': cluster_labels,
            'cluster_counts': cluster_counts
        }
        
        print(f"Clustering with k={k} completed")
    
    # 保存结果
    output_results = {
        'combined_data': combined_data,
        'k_results': results,
        'k_values': k_values
    }
    
    output_file = os.path.join(output_path, "combined_cluster_analysis_results.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(output_results, f)
    
    print(f"Results saved to {output_file}")
    
    return output_results

def plot_combined_zipf_curves():
    # 加载结果
    input_file = os.path.join(os.getcwd(), "quasi-language", "combined_cluster_analysis_results.pkl")
    with open(input_file, 'rb') as f:
        results = pickle.load(f)

    output_path = os.path.join(os.getcwd(), "quasi-language")

    # 创建2行3列的图表布局
    fig = plt.figure(figsize=(18, 12))
    
    # 创建跨越两个垂直位置的主图（占据位置1和位置4，即原位置和placeholder 3）
    ax_main = plt.subplot2grid((2, 3), (0, 0), rowspan=2)
    
    # 定义颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    k_values = results['k_values']
    
    # 存储alpha值用于标注
    alpha_values = []
    
    # 为每个k值绘制Zipf曲线
    for i, k in enumerate(k_values):
        cluster_counts = results['k_results'][k]['cluster_counts']
        
        # 按频率降序排列
        sorted_counts = np.sort(cluster_counts)[::-1]
        ranks = np.arange(1, len(sorted_counts) + 1)
        
        # 绘制log-log图，统一使用小圆点标记
        line, = ax_main.loglog(ranks, sorted_counts, 'o-', color=colors[i], 
                              label=f'k={k}', markersize=3, linewidth=1.5, alpha=0.8)
        
        # 计算Zipf指数
        if len(sorted_counts) > 1:
            log_ranks = np.log(ranks)
            log_counts = np.log(sorted_counts)
            slope, intercept = np.polyfit(log_ranks, log_counts, 1)
            alpha = -slope
            alpha_values.append(alpha)
            print(f"Zipf exponent for k={k}: {alpha:.3f}")
            
            # 绘制对应的直线拟合（同颜色虚线）
            fitted_values = np.exp(intercept) * ranks ** slope
            ax_main.loglog(ranks, fitted_values, '--', color=colors[i], 
                          linewidth=1.5, alpha=0.8)
    
    # 绘制标准Zipf曲线 (alpha=1)
    # 取第一条曲线的rank范围作为标准曲线的范围，并延长一些
    first_cluster_counts = results['k_results'][k_values[0]]['cluster_counts']
    sorted_counts_first = np.sort(first_cluster_counts)[::-1]
    max_rank = len(sorted_counts_first)
    # 延长到1.5倍的长度
    extended_ranks = np.arange(1, int(max_rank * 1.5) + 1)
    
    # 生成标准Zipf分布 (C/r where C is normalization常数)
    C = sorted_counts_first[0]  # 第一个点的频率作为归一化常数
    standard_zipf = C / extended_ranks
    
    ax_main.loglog(extended_ranks, standard_zipf, '--', color='black', 
                  label='Standard Zipf (α=1.000)', linewidth=3, alpha=0.9)  # 加粗线条
    
    # 标注各条曲线的alpha值（调整位置避免与图例重叠）
    for i, (k, alpha) in enumerate(zip(k_values, alpha_values)):
        ax_main.text(0.05, 0.95 - i*0.05, f'k={k}: α={alpha:.3f}', 
                    transform=ax_main.transAxes, fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.7),
                    verticalalignment='top')
    
    # 标注标准Zipf曲线
    ax_main.text(0.05, 0.95 - len(k_values)*0.05, f'Standard: α=1.000', 
                transform=ax_main.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.9),
                verticalalignment='top')
    
    ax_main.set_title('Zipf Curves for Different k Values (Combined Data)', fontsize=14, pad=15, fontweight='bold')
    ax_main.set_xlabel('Rank (log scale)', fontsize=12, fontweight='bold')
    ax_main.set_ylabel('Frequency (log scale)', fontsize=12, fontweight='bold')
    ax_main.legend(fontsize=10, loc='upper right')
    ax_main.grid(True, which="both", ls="-", alpha=0.3)
    
    # 右上角 - Frequency Distribution Density Heatmap
    ax_heatmap = plt.subplot2grid((2, 3), (0, 1))
    
    # 收集所有频率数据
    all_cluster_counts = []
    k_labels = []
    
    for k in k_values:
        cluster_counts = results['k_results'][k]['cluster_counts']
        all_cluster_counts.extend(cluster_counts)
        k_labels.extend([f'k={k}'] * len(cluster_counts))
    
    # 转换为numpy数组
    all_cluster_counts = np.array(all_cluster_counts)
    
    # 创建频率区间的边界（使用对数区间）
    freq_min, freq_max = all_cluster_counts.min(), all_cluster_counts.max()
    if freq_min <= 0:
        freq_min = 1  # 避免log(0)
    
    # 使用对数刻度创建区间
    log_min, log_max = np.log10(freq_min), np.log10(freq_max)
    num_bins = 50
    log_bins = np.linspace(log_min, log_max, num_bins + 1)
    bins = 10 ** log_bins
    
    # 计算每个k值在各频率区间的密度
    heatmap_data = np.zeros((len(k_values), num_bins))
    
    for i, k in enumerate(k_values):
        cluster_counts = results['k_results'][k]['cluster_counts']
        hist, _ = np.histogram(cluster_counts, bins=bins)
        # 归一化到0-1
        if np.sum(hist) > 0:
            heatmap_data[i, :] = hist / np.sum(hist)
    
    # 绘制热力图
    im = ax_heatmap.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', origin='lower')
    
    # 设置坐标轴
    ax_heatmap.set_yticks(range(len(k_values)))
    ax_heatmap.set_yticklabels([f'k={k}' for k in k_values])
    # 只显示部分x轴标签以避免拥挤
    xticks = np.linspace(0, num_bins-1, 6).astype(int)
    xtick_labels = [f'{int(bins[i])}' for i in xticks]
    ax_heatmap.set_xticks(xticks)
    ax_heatmap.set_xticklabels(xtick_labels, rotation=45)
    ax_heatmap.set_xlabel('Frequency (log scale)')
    ax_heatmap.set_ylabel('k Values')
    ax_heatmap.set_title('Frequency Distribution Density Heatmap')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax_heatmap)
    cbar.set_label('Density')
    
    # 正下方 - Statistical Indicators Multi-dimensional Comparison
    ax_bar = plt.subplot2grid((2, 3), (1, 0))
    
    # 计算用于柱状图的指标
    bar_metrics = {
        'Overall Zipf': [],
        'Top-K Slope': [],
        'Gini Coefficient': [],
        'Heavy Tail Index': []
    }
    
    for k in k_values:
        cluster_counts = results['k_results'][k]['cluster_counts']
        sorted_counts = np.sort(cluster_counts)[::-1]
        
        # 计算指标
        overall_zipf = calculate_overall_zipf_conformity(sorted_counts)
        top_k_slope = calculate_top_k_slope_conformity(sorted_counts)
        gini_coeff = calculate_gini_coefficient(cluster_counts)
        heavy_tail_idx = calculate_heavy_tail_feature(sorted_counts)
        
        # 确保所有值都是标量
        if isinstance(overall_zipf, np.ndarray):
            overall_zipf = overall_zipf.item() if overall_zipf.size == 1 else overall_zipf[0]
        if isinstance(top_k_slope, np.ndarray):
            top_k_slope = top_k_slope.item() if top_k_slope.size == 1 else top_k_slope[0]
        if isinstance(gini_coeff, np.ndarray):
            gini_coeff = gini_coeff.item() if gini_coeff.size == 1 else gini_coeff[0]
        if isinstance(heavy_tail_idx, np.ndarray):
            heavy_tail_idx = heavy_tail_idx.item() if heavy_tail_idx.size == 1 else heavy_tail_idx[0]
        
        bar_metrics['Overall Zipf'].append(overall_zipf)
        bar_metrics['Top-K Slope'].append(top_k_slope)
        bar_metrics['Gini Coefficient'].append(gini_coeff)
        bar_metrics['Heavy Tail Index'].append(heavy_tail_idx)
    
    # 绘制分组柱状图
    x = np.arange(len(k_values))  # k值的位置
    width = 0.2  # 柱状图的宽度
    
    # 为每个指标绘制柱状图
    ax_bar.bar(x - 1.5*width, bar_metrics['Overall Zipf'], width, label='Overall Zipf', color=colors[0])
    ax_bar.bar(x - 0.5*width, bar_metrics['Top-K Slope'], width, label='Top-K Slope', color=colors[1])
    ax_bar.bar(x + 0.5*width, bar_metrics['Gini Coefficient'], width, label='Gini Coefficient', color=colors[2])
    ax_bar.bar(x + 1.5*width, bar_metrics['Heavy Tail Index'], width, label='Heavy Tail Index', color=colors[3])
    
    # 设置坐标轴
    ax_bar.set_xlabel('k Values')
    ax_bar.set_ylabel('Metric Values (0-1 normalized)')
    ax_bar.set_title('Statistical Indicators Multi-dimensional Comparison')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f'k={k}' for k in k_values])
    ax_bar.set_ylim([0, 1])
    ax_bar.legend()
    ax_bar.grid(True, alpha=0.3)
    
    # 右下角 - Frequency Distribution Statistical Box Plot
    ax_box = plt.subplot2grid((2, 3), (1, 1))
    
    # 准备箱线图数据
    box_data = []
    box_labels = []
    
    for k in k_values:
        cluster_counts = results['k_results'][k]['cluster_counts']
        # 使用对数频率
        log_counts = np.log10(cluster_counts + 1e-10)  # 添加小值避免log(0)
        box_data.append(log_counts)
        box_labels.append(f'k={k}')
    
    # 绘制箱线图
    box_plot = ax_box.boxplot(box_data, labels=box_labels, patch_artist=True, showmeans=True, meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
    
    # 设置颜色
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # 设置坐标轴
    ax_box.set_xlabel('k Values')
    ax_box.set_ylabel('Log10 Frequency')
    ax_box.set_title('Frequency Distribution Statistical Box Plot')
    ax_box.grid(True, alpha=0.3)
    
    # 创建占位符（位置3, 5, 6）
    placeholder_labels = ['Placeholder 1', 'Placeholder 2', 'Placeholder 3']
    positions = [(0, 2), (1, 1), (1, 2)]  # 对应位置3, 5, 6
    
    # 占位符1（位置3）用于放置右上角热力图
    # 占位符2（位置5）用于放置正下方柱状图
    # 占位符3（位置6）用于放置右下角箱线图
    
    # 调整子图间距
    plt.tight_layout()
    
    # 保存图表
    output_file = os.path.join(output_path, "combined_zipf_curves_2x3_layout.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Combined Zipf curves in 2x3 layout saved to {output_file}")
    
    # 同时保存PDF版本
    output_file_pdf = os.path.join(output_path, "combined_zipf_curves_2x3_layout.pdf")
    plt.savefig(output_file_pdf, dpi=300, bbox_inches='tight')
    print(f"Combined Zipf curves in 2x3 layout saved to {output_file_pdf}")
    
    plt.close()

if __name__ == "__main__":
    # 执行聚类分析
    results = process_combined_data_various_k()
    
    # 绘制Zipf曲线
    plot_combined_zipf_curves()