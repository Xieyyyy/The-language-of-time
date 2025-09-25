import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
import matplotlib.colors as mcolors
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import seaborn as sns
from matplotlib import rcParams
import logging
import time

# 设置全局字体和样式
rcParams['font.size'] = 12
rcParams['font.family'] = 'DejaVu Sans'
rcParams['axes.labelsize'] = 12
rcParams['axes.titlesize'] = 14
rcParams['xtick.labelsize'] = 10
rcParams['ytick.labelsize'] = 10
rcParams['legend.fontsize'] = 11
rcParams['figure.titlesize'] = 16

# 设置seaborn样式
sns.set_style("whitegrid")
sns.set_palette("husl")

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def visualize_all_clusters():
    # 加载之前的结果
    results_path = "cluster_analysis_results.pkl"
    output_path = "."
    
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    
    logger.info("Loaded cluster analysis results")
    
    # 合并所有数据集的数据和标签
    all_data = []
    all_labels = []
    dataset_names = []
    
    for dataset_name, result in results.items():
        flattened_data = result['flattened_data']
        cluster_labels = result['cluster_labels']
        
        all_data.append(flattened_data)
        all_labels.append(cluster_labels)
        dataset_names.extend([dataset_name] * len(flattened_data))
    
    # 合并所有数据
    all_data = np.vstack(all_data)
    all_labels = np.concatenate(all_labels)
    
    logger.info(f"Combined data shape: {all_data.shape}")
    logger.info(f"Combined labels shape: {all_labels.shape}")
    logger.info(f"Number of unique clusters: {len(np.unique(all_labels))}")
    
# 使用TSNE降维到2维（仅t-SNE采样10000个点）
    logger.info("Running TSNE dimensionality reduction to 2D...")
    start_time = time.time()
    if len(all_data) > 50000:
        sample_indices = np.random.choice(len(all_data), 50000, replace=False)
        tsne_data = all_data[sample_indices]
        tsne_labels = all_labels[sample_indices]
        logger.info("Randomly sampled 50000 points for t-SNE visualization")
    else:
        tsne_data = all_data
        tsne_labels = all_labels
        logger.info(f"Using all {len(all_data)} points for t-SNE visualization")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, verbose=True)
    logger.info("Starting t-SNE computation...")
    tsne_result = tsne.fit_transform(tsne_data)
    
    t_sne_time = time.time() - start_time
    logger.info(f"TSNE completed in {t_sne_time:.2f} seconds")
    logger.info(f"TSNE result shape: {tsne_result.shape}")
    
    # 计算每个cluster的数据点数量（基于完整数据）
    logger.info("Computing cluster statistics...")
    cluster_counts = np.bincount(all_labels)
    
    # 获取排序索引（从大到小）
    sorted_indices = np.argsort(cluster_counts)[::-1]
    
    # 按照排序后的顺序重新排列数据
    sorted_cluster_counts = cluster_counts[sorted_indices]
    
    # 计算当前数据的频率排名
    sorted_counts = cluster_counts[sorted_indices]
    
    # 计算排名（从1开始）
    ranks = np.arange(1, len(sorted_counts) + 1)
    
    # 获取唯一的cluster标签
    unique_clusters = np.unique(all_labels)
    n_clusters = len(unique_clusters)
    
    # 生成一致的颜色映射
    if n_clusters <= 20:
        base_colors = plt.cm.tab20(np.linspace(0, 1, n_clusters))
    else:
        base_colors = plt.cm.hsv(np.linspace(0, 0.9, n_clusters))
    
    # 创建包含五个子图的图形：上排3个，下排2个居中布局
    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(24, 12))  # 调整图形大小以优化居中显示
    # 取消整体标题

    # 第一行第一个子图：t-SNE可视化
    ax1 = plt.subplot2grid((2, 6), (0, 0), colspan=2)
    
    # 使用一致的颜色映射
    colors = base_colors
    
    # 绘制每个cluster的点（基于t-SNE采样数据）
    for i, cluster in enumerate(unique_clusters):
        mask = tsne_labels == cluster
        ax1.scatter(tsne_result[mask, 0], tsne_result[mask, 1], 
                  c=[colors[i]], alpha=0.7, s=8, edgecolors='white', linewidths=0.1)
    
    ax1.set_title('2D t-SNE Visualization by Cluster', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('t-SNE Component 1', fontsize=12, fontweight='medium')
    ax1.set_ylabel('t-SNE Component 2', fontsize=12, fontweight='medium')
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 美化边框
    for spine in ax1.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    
    # 设置坐标轴范围，让数据点更好地填充图形
    x_min, x_max = tsne_result[:, 0].min(), tsne_result[:, 0].max()
    y_min, y_max = tsne_result[:, 1].min(), tsne_result[:, 1].max()
    
    # 添加一些边距
    x_margin = (x_max - x_min) * 0.05
    y_margin = (y_max - y_min) * 0.05
    
    ax1.set_xlim(x_min - x_margin, x_max + x_margin)
    ax1.set_ylim(y_min - y_margin, y_max + y_margin)
    
    # 在子图正下方添加标号(A)
    ax1.text(0.5, -0.15, '(A)', transform=ax1.transAxes, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # 第一行第二个子图：cluster频数统计（按频数从大到小排列）
    ax2 = plt.subplot2grid((2, 6), (0, 2), colspan=2)
    
    # 使用渐变色彩
    bar_colors = plt.cm.viridis(np.linspace(0.2, 0.9, n_clusters))
    
    # 绘制条形图
    bars = ax2.bar(range(n_clusters), sorted_cluster_counts, color=bar_colors, 
                   edgecolor='white', linewidth=0.8, alpha=0.85)
    
    ax2.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Cluster ID (Sorted by Size)', fontsize=12, fontweight='medium')
    ax2.set_ylabel('Number of Data Points', fontsize=12, fontweight='medium')
    
    # 设置x轴标签为cluster ID，垂直排列
    ax2.set_xticks(range(n_clusters))
    ax2.set_xticklabels(unique_clusters[sorted_indices], rotation=90, ha='center')
    
    # 在每个条形上显示数值，垂直排列
    for i, (bar, count) in enumerate(zip(bars, sorted_cluster_counts)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height + max(sorted_cluster_counts)*0.01, 
                f'{count:,}', ha='center', va='bottom', fontsize=9, fontweight='medium', 
                rotation=90)
    
    # 美化网格和边框
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax2.set_axisbelow(True)
    for spine in ax2.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # 在子图正下方添加标号(B)
    ax2.text(0.5, -0.15, '(B)', transform=ax2.transAxes, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # 第一行第三个子图：Zipf定律验证
    ax3 = plt.subplot2grid((2, 6), (0, 4), colspan=2)
    
    # 绘制当前数据的log-log图，使用更美观的样式
    ax3.loglog(ranks, sorted_counts, 'o-', color='#2E86AB', label='Observed Data', 
               markersize=6, linewidth=2.5, markeredgecolor='white', markeredgewidth=0.5, alpha=0.8)
    
    # 计算Zipf指数（通过线性拟合log-log图）
    log_ranks = np.log(ranks)
    log_counts = np.log(sorted_counts)
    slope, intercept = np.polyfit(log_ranks, log_counts, 1)
    observed_exponent = -slope  # Zipf指数是斜率的负值
    
    # 生成标准Zipf定律的数据（NLP中的典型情况）
    # Zipf定律通常表示为 f(r) = C / r^s，其中s通常接近1
    # 我们使用标准参数生成理论曲线进行比较
    s = 1.0  # 标准Zipf指数
    C = sorted_counts[0] * (1 ** s)  # 归一化常数，使第一项匹配
    
    # 生成理论Zipf分布
    zipf_theoretical = C / (ranks ** s)
    
    # 绘制标准Zipf定律的log-log图
    ax3.loglog(ranks, zipf_theoretical, '--', color='#A23B72', label='Zipf Law (s=1.0)', 
               linewidth=3, alpha=0.9)
    
    ax3.set_title('Zipf Law Verification', fontsize=14, fontweight='bold', pad=15)
    ax3.set_xlabel('Rank (log scale)', fontsize=12, fontweight='medium')
    ax3.set_ylabel('Frequency (log scale)', fontsize=12, fontweight='medium')
    
    # 在图上标注Zipf指数（精确到小数点后三位）
    ax3.text(0.05, 0.95, f'Observed Exponent: {observed_exponent:.3f}', 
             transform=ax3.transAxes, fontsize=11, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
             verticalalignment='top')
    ax3.text(0.05, 0.85, 'Standard Exponent: 1.000', 
             transform=ax3.transAxes, fontsize=11, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
             verticalalignment='top')
    
    # 美化图例
    legend = ax3.legend(frameon=True, fancybox=True, shadow=True, loc='upper right')
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_alpha(0.9)
    
    # 美化网格
    ax3.grid(True, which="both", linestyle='--', alpha=0.4, color='gray')
    ax3.set_axisbelow(True)
    
    # 美化边框
    for spine in ax3.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    
    # 在子图正下方添加标号(C)
    ax3.text(0.5, -0.15, '(C)', transform=ax3.transAxes, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # 第二行第一个子图：簇中心距离分布图（D图）- 居中位置
    ax4 = plt.subplot2grid((2, 6), (1, 1), colspan=2)
    
    # 计算每个簇的中心（基于完整数据）
    logger.info("Computing cluster centers...")
    cluster_centers = []
    unique_clusters = np.unique(all_labels)
    for cluster in tqdm(unique_clusters, desc="Computing centers"):
        mask = all_labels == cluster
        if np.sum(mask) >= 10:  # 只考虑至少有10个点的簇
            center = np.mean(all_data[mask], axis=0)
            cluster_centers.append(center)
    
    cluster_centers = np.array(cluster_centers)
    
    # 计算所有簇中心之间的成对欧氏距离
    logger.info("Computing pairwise distances...")
    pairwise_distances = []
    n_centers = len(cluster_centers)
    for i in tqdm(range(n_centers), desc="Computing distances"):
        for j in range(i+1, n_centers):
            distance = np.linalg.norm(cluster_centers[i] - cluster_centers[j])
            pairwise_distances.append(distance)
    
    pairwise_distances = np.array(pairwise_distances)
    
    # 计算均值和中位数
    mean_distance = np.mean(pairwise_distances) if len(pairwise_distances) > 0 else 0
    median_distance = np.median(pairwise_distances) if len(pairwise_distances) > 0 else 0
    
    # 绘制直方图，使用更美观的样式
    if len(pairwise_distances) > 0:
        _, bins, patches = ax4.hist(pairwise_distances, bins=25, color='#50C878', 
                                   edgecolor='white', linewidth=1.2, alpha=0.8)
        
        # 使用渐变色
        for i, patch in enumerate(patches):
            patch.set_facecolor(plt.cm.viridis(i / len(patches)))
        
        # 添加均值和中位数的虚线，使用更好的样式
        ax4.axvline(mean_distance, color='#FF6B6B', linestyle='--', linewidth=3, alpha=0.9,
                    label=f'Mean: {mean_distance:.2f}')
        ax4.axvline(median_distance, color='#4ECDC4', linestyle='--', linewidth=3, alpha=0.9,
                    label=f'Median: {median_distance:.2f}')
    
    ax4.set_title('Inter-Cluster Distance Distribution', fontsize=14, fontweight='bold', pad=15)
    ax4.set_xlabel('Euclidean Distance', fontsize=12, fontweight='medium')
    ax4.set_ylabel('Frequency', fontsize=12, fontweight='medium')
    
    # 美化图例
    if len(pairwise_distances) > 0:
        legend = ax4.legend(frameon=True, fancybox=True, shadow=True, loc='upper right')
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_alpha(0.9)
    
    # 美化网格和边框
    ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax4.set_axisbelow(True)
    for spine in ax4.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    
    # 在子图正下方添加标号(D)
    ax4.text(0.5, -0.15, '(D)', transform=ax4.transAxes, ha='center', va='top', fontsize=16, fontweight='bold')
    
    # 第二行第二个子图：WCSS（簇内平方和）条形图（E图）- 居中位置
    ax5 = plt.subplot2grid((2, 6), (1, 3), colspan=2)
    
    # 计算每个簇的WCSS（簇内平方和，基于完整数据）
    logger.info("Computing WCSS values...")
    wcss_values = []
    for cluster in tqdm(unique_clusters, desc="Computing WCSS"):
        mask = all_labels == cluster
        cluster_data = all_data[mask]
        center = np.mean(cluster_data, axis=0)
        # 计算每个点到簇中心的平方距离之和
        squared_distances = np.sum((cluster_data - center) ** 2, axis=1)
        wcss = np.sum(squared_distances)
        wcss_values.append(wcss)
    
    wcss_values = np.array(wcss_values)
    
    # 按WCSS值从高到低排序
    sorted_wcss_indices = np.argsort(wcss_values)[::-1]
    sorted_wcss_values = wcss_values[sorted_wcss_indices]
    sorted_cluster_ids = unique_clusters[sorted_wcss_indices]
    
    # 绘制条形图，使用更美观的样式
    bar_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(sorted_wcss_values)))
    bars = ax5.bar(range(len(sorted_wcss_values)), sorted_wcss_values, 
                   color=bar_colors, edgecolor='white', linewidth=0.8, alpha=0.85)
    
    ax5.set_title('Within-Cluster Variance (WCSS)', fontsize=14, fontweight='bold', pad=15)
    ax5.set_xlabel('Cluster ID (Sorted by WCSS)', fontsize=12, fontweight='medium')
    ax5.set_ylabel('WCSS Value', fontsize=12, fontweight='medium')
    
    # 设置x轴标签为cluster ID，垂直排列
    ax5.set_xticks(range(len(sorted_cluster_ids)))
    ax5.set_xticklabels(sorted_cluster_ids, rotation=90, ha='center')
    
    # 在每个条形上显示数值，垂直排列
    for i, (bar, value) in enumerate(zip(bars, sorted_wcss_values)):
        height = bar.get_height()
        # 根据数值大小调整显示格式
        if value >= 1000:
            display_value = f'{value/1000:.1f}K'
        else:
            display_value = f'{value:.0f}'
        ax5.text(bar.get_x() + bar.get_width()/2, height + max(sorted_wcss_values)*0.01, 
                display_value, ha='center', va='bottom', fontsize=9, fontweight='medium', 
                rotation=90)
    
    # 美化网格和边框
    ax5.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax5.set_axisbelow(True)
    for spine in ax5.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('#333333')
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    
    # 在子图正下方添加标号(E)
    ax5.text(0.5, -0.15, '(E)', transform=ax5.transAxes, ha='center', va='top', fontsize=16, fontweight='bold')


    # 调整子图间距和整体布局 - 5图布局(上排3个，下排2个居中)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])  # 调整边距使整体居中
    plt.subplots_adjust(wspace=0.3, hspace=0.4, left=0.08, right=0.92)  # 优化5图布局
    
    # 保存为高质量PDF
    logger.info("Saving visualizations...")
    output_file = os.path.join(output_path, "combined_visualization.pdf")
    plt.savefig(output_file, format='pdf', bbox_inches='tight', dpi=300, 
                facecolor='white', edgecolor='none')
    logger.info(f"✅ PDF saved: {output_file}")
    
    # 同时保存高质量PNG版本
    png_file = os.path.join(output_path, "combined_visualization.png")
    plt.savefig(png_file, format='png', bbox_inches='tight', dpi=300, 
                facecolor='white', edgecolor='none')
    logger.info(f"✅ PNG saved: {png_file}")
    
    # 同时保存数据（t-SNE采样数据）
    logger.info("Saving t-SNE data...")
    tsne_data = {
        'tsne_result': tsne_result,
        'cluster_labels': tsne_labels if len(all_data) > 10000 else all_labels,
        'dataset_names': dataset_names
    }
    
    tsne_file = os.path.join(output_path, "tsne_data.pkl")
    with open(tsne_file, 'wb') as f:
        pickle.dump(tsne_data, f)
    logger.info(f"✅ Data saved: {tsne_file}")
    
    # 打印统计信息（基于完整数据）
    logger.info("=" * 60)
    logger.info("🎉 VISUALIZATION COMPLETED SUCCESSFULLY!")
    logger.info("=" * 60)
    logger.info(f"📊 Total data points: {len(all_data):,}")
    logger.info(f"🔢 Number of clusters: {n_clusters}")
    logger.info(f"📈 Cluster distribution: {cluster_counts}")
    logger.info("=" * 60)
    
    plt.show()
    
    return tsne_result, all_labels, dataset_names

if __name__ == "__main__":
    tsne_result, cluster_labels, dataset_names = visualize_all_clusters()