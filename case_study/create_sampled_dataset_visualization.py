#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
采样数据集聚类分布可视化

创建采样数据集（每数据集50k样本）的聚类分布PDF图
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def load_sampled_clustering_results():
    """加载采样数据聚类结果"""
    print("加载采样数据聚类结果...")

    try:
        with open("clustering_results_sampled.pkl", 'rb') as f:
            results = pickle.load(f)

        cluster_stats = results['analysis_results']['cluster_stats']
        total_samples = results['analysis_results']['total_samples']
        print(f"成功加载采样数据: {total_samples:,} 样本")

        return cluster_stats, total_samples, results

    except Exception as e:
        print(f"加载采样数据失败: {e}")
        return None, None, None

def create_sampled_dataset_visualization(cluster_stats, total_samples, save_path="case_study/sampled_dataset_clustering.pdf"):
    """创建采样数据集聚类分布可视化"""

    if cluster_stats is None:
        print("无法创建可视化，数据加载失败")
        return

    print("创建采样数据集聚类分布可视化...")

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 准备数据
    cluster_ids = list(range(32))
    counts = [cluster_stats[i]['count'] for i in cluster_ids]
    percentages = [count / total_samples * 100 for count in counts]

    # 创建DataFrame
    df = pd.DataFrame({
        'cluster_id': cluster_ids,
        'count': counts,
        'percentage': percentages
    })

    # 按样本数排序
    df_sorted = df.sort_values('count', ascending=False)

    # 创建2x2子图布局
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'采样数据集聚类分布分析\n每数据集50k样本，总样本数: {total_samples:,}', fontsize=16, fontweight='bold')

    # 1. 频率分布条形图
    ax1 = axes[0, 0]
    bars = ax1.bar(range(len(df_sorted)), df_sorted['percentage'], color='lightcoral', alpha=0.7)
    ax1.set_xlabel('聚类 (按样本数排序)')
    ax1.set_ylabel('频率 (%)')
    ax1.set_title('聚类频率分布')
    ax1.set_xticks(range(len(df_sorted)))
    ax1.set_xticklabels([f'Cluster {cid}' for cid in df_sorted['cluster_id']], rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    # 添加数值标签
    for i, (bar, pct) in enumerate(zip(bars, df_sorted['percentage'])):
        if pct > 1:  # 只显示大于1%的标签
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{pct:.1f}%', ha='center', va='bottom', fontsize=8)

    # 2. 聚类大小饼图
    ax2 = axes[0, 1]
    # 只显示前8个聚类，其余归为"其他"
    top_8 = df_sorted.head(8)
    others = df_sorted.iloc[8:]

    pie_data = list(top_8['percentage'])
    pie_labels = [f'Cluster {cid}' for cid in top_8['cluster_id']]

    if len(others) > 0:
        pie_data.append(others['percentage'].sum())
        pie_labels.append('其他')

    colors = plt.cm.Set3(np.linspace(0, 1, len(pie_data)))
    wedges, texts, autotexts = ax2.pie(pie_data, labels=pie_labels, autopct='%1.1f%%',
                                       colors=colors, startangle=90)
    ax2.set_title('前8个聚类占比分布')

    # 3. 样本数分布直方图
    ax3 = axes[1, 0]
    ax3.hist(counts, bins=20, color='lightyellow', alpha=0.7, edgecolor='black')
    ax3.set_xlabel('样本数')
    ax3.set_ylabel('聚类数量')
    ax3.set_title('聚类大小分布')
    ax3.grid(True, alpha=0.3)

    # 添加统计信息
    mean_count = np.mean(counts)
    median_count = np.median(counts)
    ax3.axvline(mean_count, color='red', linestyle='--', label=f'均值: {mean_count:,.0f}')
    ax3.axvline(median_count, color='blue', linestyle='--', label=f'中位数: {median_count:,.0f}')
    ax3.legend()

    # 4. 累积分布图
    ax4 = axes[1, 1]
    cumulative = np.cumsum(df_sorted['percentage'])
    ax4.plot(range(len(cumulative)), cumulative, marker='o', color='orange', linewidth=2, markersize=4)
    ax4.set_xlabel('聚类数量')
    ax4.set_ylabel('累积百分比 (%)')
    ax4.set_title('累积分布图')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 100)

    # 添加关键点标注
    for i, pct in enumerate(cumulative):
        if pct >= 50 and i == 0 or (i > 0 and cumulative[i-1] < 50 and pct >= 50):
            ax4.annotate(f'50%: {i+1}个聚类', (i, pct), xytext=(5, 5),
                        textcoords='offset points', fontsize=9, color='red')
        if pct >= 80 and i == 0 or (i > 0 and cumulative[i-1] < 80 and pct >= 80):
            ax4.annotate(f'80%: {i+1}个聚类', (i, pct), xytext=(5, 5),
                        textcoords='offset points', fontsize=9, color='blue')
        if pct >= 95 and i == 0 or (i > 0 and cumulative[i-1] < 95 and pct >= 95):
            ax4.annotate(f'95%: {i+1}个聚类', (i, pct), xytext=(5, 5),
                        textcoords='offset points', fontsize=9, color='green')

    plt.tight_layout()

    # 保存PDF
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', format='pdf')
    print(f"采样数据集可视化保存到: {save_path}")

    # 保存PNG版本
    png_path = save_path.replace('.pdf', '.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"PNG版本保存到: {png_path}")

    plt.close()

    return df_sorted

def print_sampled_dataset_statistics(df, total_samples):
    """打印采样数据集统计信息"""
    print("\n" + "="*80)
    print("采样数据集聚类统计信息")
    print("="*80)

    print(f"\n1. 基本统计:")
    print(f"   - 总样本数: {total_samples:,}")
    print(f"   - 聚类数量: 32")
    print(f"   - 平均每聚类样本数: {total_samples/32:,.0f}")
    print(f"   - 采样策略: 每数据集50k样本")

    print(f"\n2. 前10个聚类:")
    for i, (_, row) in enumerate(df.head(10).iterrows()):
        print(f"   {i+1}. Cluster {int(row['cluster_id'])}: {row['count']:,.0f} 样本 ({row['percentage']:.2f}%)")

    print(f"\n3. 聚类分布特征:")
    print(f"   - 最大聚类: {df['count'].max():,.0f} 样本")
    print(f"   - 最小聚类: {df['count'].min():,.0f} 样本")
    print(f"   - 中位数: {df['count'].median():,.0f} 样本")
    print(f"   - 标准差: {df['count'].std():,.0f} 样本")

    # 计算集中度指标
    top_1_pct = df.iloc[0]['percentage']
    top_5_pct = df.head(5)['percentage'].sum()
    top_10_pct = df.head(10)['percentage'].sum()

    print(f"\n4. 集中度分析:")
    print(f"   - Top 1占比: {top_1_pct:.1f}%")
    print(f"   - Top 5占比: {top_5_pct:.1f}%")
    print(f"   - Top 10占比: {top_10_pct:.1f}%")

    # 计算基尼系数（简单版本）
    sorted_counts = df['count'].sort_values(ascending=False).values
    n = len(sorted_counts)
    gini = 0
    for i in range(n):
        for j in range(n):
            gini += abs(sorted_counts[i] - sorted_counts[j])
    gini = gini / (2 * n * sorted_counts.sum())

    print(f"   - 基尼系数: {gini:.3f}")

def main():
    """主函数"""
    print("=== 采样数据集聚类分布可视化 ===")

    try:
        # 1. 加载数据
        cluster_stats, total_samples, results = load_sampled_clustering_results()

        if cluster_stats is None:
            print("数据加载失败，退出分析")
            return

        # 2. 创建可视化
        df_sorted = create_sampled_dataset_visualization(cluster_stats, total_samples)

        # 3. 打印统计信息
        print_sampled_dataset_statistics(df_sorted, total_samples)

        # 4. 保存详细数据
        csv_path = "case_study/sampled_dataset_clustering_stats.csv"
        df_sorted.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"\n详细统计数据保存到: {csv_path}")

        print("\n=== 采样数据集分析完成 ===")
        print("输出文件:")
        print("  - case_study/sampled_dataset_clustering.pdf")
        print("  - case_study/sampled_dataset_clustering.png")
        print("  - case_study/sampled_dataset_clustering_stats.csv")

    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()