#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
全量数据 vs 采样数据聚类频率对比分析

对比分析全量数据(88M+样本)和采样数据(每个数据集50k样本)的聚类分布差异
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import os

def load_clustering_results(full_path="clustering_results.pkl",
                           sampled_path="case_study/clustering_results_sampled.pkl"):
    """
    加载全量数据和采样数据的聚类结果

    参数:
        full_path: 全量数据结果路径
        sampled_path: 采样数据结果路径

    返回:
        full_stats, sampled_stats: 两种数据的聚类统计信息
    """
    print("加载聚类结果...")

    # 加载全量数据
    try:
        with open(full_path, 'rb') as f:
            full_results = pickle.load(f)
        full_stats = full_results['analysis_results']['cluster_stats']
        full_total = full_results['analysis_results']['total_samples']
        print(f"全量数据: {full_total:,} 样本")
    except Exception as e:
        print(f"加载全量数据失败: {e}")
        return None, None

    # 加载采样数据
    try:
        with open(sampled_path, 'rb') as f:
            sampled_results = pickle.load(f)
        sampled_stats = sampled_results['analysis_results']['cluster_stats']
        sampled_total = sampled_results['analysis_results']['total_samples']
        print(f"采样数据: {sampled_total:,} 样本")
    except Exception as e:
        print(f"加载采样数据失败: {e}")
        return None, None

    return full_stats, sampled_stats

def analyze_frequency_differences(full_stats, sampled_stats):
    """
    分析两种采样方式的频率差异

    参数:
        full_stats: 全量数据统计
        sampled_stats: 采样数据统计

    返回:
        comparison_df: 对比结果DataFrame
    """
    print("\n分析频率差异...")

    # 计算总样本数
    full_total = sum(stats['count'] for stats in full_stats.values())
    sampled_total = sum(stats['count'] for stats in sampled_stats.values())

    comparison_data = []

    # 对比每个聚类
    for cluster_id in range(32):
        full_count = full_stats[cluster_id]['count']
        sampled_count = sampled_stats[cluster_id]['count']

        full_pct = (full_count / full_total) * 100
        sampled_pct = (sampled_count / sampled_total) * 100

        # 计算差异
        pct_diff = sampled_pct - full_pct
        relative_diff = ((sampled_pct - full_pct) / full_pct * 100) if full_pct > 0 else 0

        comparison_data.append({
            'cluster_id': cluster_id,
            'full_count': full_count,
            'sampled_count': sampled_count,
            'full_percentage': full_pct,
            'sampled_percentage': sampled_pct,
            'percentage_diff': pct_diff,
            'relative_diff_pct': relative_diff
        })

    # 创建DataFrame
    comparison_df = pd.DataFrame(comparison_data)

    # 按全量数据的样本数排序
    comparison_df = comparison_df.sort_values('full_count', ascending=False)

    return comparison_df

def create_comparison_visualization(comparison_df, save_path="cluster_frequency_comparison.png"):
    """
    创建对比可视化图表

    参数:
        comparison_df: 对比数据
        save_path: 保存路径
    """
    print("创建对比可视化...")

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建2x2子图布局
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 频率对比条形图 (前15个聚类)
    top_15 = comparison_df.head(15)

    ax1 = axes[0, 0]
    x = np.arange(len(top_15))
    width = 0.35

    ax1.bar(x - width/2, top_15['full_percentage'], width,
            label='全量数据 (88M+)', alpha=0.8, color='#1f77b4')
    ax1.bar(x + width/2, top_15['sampled_percentage'], width,
            label='采样数据 (50k/dataset)', alpha=0.8, color='#ff7f0e')

    ax1.set_xlabel('聚类 (按全量数据排序)')
    ax1.set_ylabel('频率 (%)')
    ax1.set_title('前15个聚类的频率对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Cluster {cid}' for cid in top_15['cluster_id']],
                        rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 频率差异图
    ax2 = axes[0, 1]
    ax2.scatter(comparison_df['full_percentage'], comparison_df['percentage_diff'],
                alpha=0.7, s=50)

    # 添加聚类标签
    for idx, row in comparison_df.iterrows():
        if abs(row['percentage_diff']) > 1:  # 只显示差异较大的标签
            ax2.annotate(f'Cluster {int(row["cluster_id"])}',
                         (row['full_percentage'], row['percentage_diff']),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax2.set_xlabel('全量数据频率 (%)')
    ax2.set_ylabel('频率差异 (采样 - 全量) %')
    ax2.set_title('频率差异分析')
    ax2.grid(True, alpha=0.3)

    # 3. 排名变化图
    ax3 = axes[1, 0]

    # 计算排名
    full_rank = comparison_df.sort_values('full_count', ascending=False)
    sampled_rank = comparison_df.sort_values('sampled_count', ascending=False)

    # 创建排名映射
    full_rank_map = {cid: i for i, cid in enumerate(full_rank['cluster_id'])}
    sampled_rank_map = {cid: i for i, cid in enumerate(sampled_rank['cluster_id'])}

    ranks_comparison = []
    for cid in range(32):
        ranks_comparison.append({
            'cluster_id': cid,
            'full_rank': full_rank_map[cid] + 1,
            'sampled_rank': sampled_rank_map[cid] + 1
        })

    ranks_df = pd.DataFrame(ranks_comparison)

    ax3.scatter(ranks_df['full_rank'], ranks_df['sampled_rank'], alpha=0.7, s=50)

    # 添加对角线
    ax3.plot([0, 32], [0, 32], 'r--', alpha=0.5)

    # 标注排名变化较大的聚类
    for idx, row in ranks_df.iterrows():
        rank_change = abs(row['full_rank'] - row['sampled_rank'])
        if rank_change > 5:  # 排名变化超过5位
            ax3.annotate(f'C{int(row["cluster_id"])}',
                         (row['full_rank'], row['sampled_rank']),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax3.set_xlabel('全量数据排名')
    ax3.set_ylabel('采样数据排名')
    ax3.set_title('聚类排名对比')
    ax3.grid(True, alpha=0.3)

    # 4. 相对差异分布
    ax4 = axes[1, 1]
    ax4.hist(comparison_df['relative_diff_pct'], bins=20, alpha=0.7,
             color='green', edgecolor='black')
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax4.set_xlabel('相对差异 (%)')
    ax4.set_ylabel('聚类数量')
    ax4.set_title('相对差异分布')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"对比可视化保存到: {save_path}")

    # 保存PDF版本
    pdf_path = str(save_path).replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', format='pdf')
    print(f"PDF版本保存到: {pdf_path}")

    plt.close()

def print_key_findings(comparison_df):
    """
    打印关键发现

    参数:
        comparison_df: 对比数据
    """
    print("\n" + "="*80)
    print("关键发现")
    print("="*80)

    # 1. 总体统计
    print(f"\n1. 数据规模对比:")
    print(f"   - 全量数据: {comparison_df['full_count'].sum():,} 样本")
    print(f"   - 采样数据: {comparison_df['sampled_count'].sum():,} 样本")
    print(f"   - 采样比例: {comparison_df['sampled_count'].sum()/comparison_df['full_count'].sum()*100:.2f}%")

    # 2. 频率差异最大的聚类
    print(f"\n2. 频率差异最大的聚类:")
    largest_diff = comparison_df.loc[comparison_df['percentage_diff'].abs().nlargest(5).index]
    for idx, row in largest_diff.iterrows():
        print(f"   - Cluster {int(row['cluster_id'])}: {row['percentage_diff']:+.2f}% " +
              f"(全量: {row['full_percentage']:.2f}%, 采样: {row['sampled_percentage']:.2f}%)")

    # 3. 排名变化最大的聚类
    print(f"\n3. 排名变化最大的聚类:")
    full_rank = comparison_df.sort_values('full_count', ascending=False)
    sampled_rank = comparison_df.sort_values('sampled_count', ascending=False)

    full_rank_map = {cid: i for i, cid in enumerate(full_rank['cluster_id'])}
    sampled_rank_map = {cid: i for i, cid in enumerate(sampled_rank['cluster_id'])}

    rank_changes = []
    for cid in range(32):
        rank_change = abs(full_rank_map[cid] - sampled_rank_map[cid])
        rank_changes.append((cid, rank_change, full_rank_map[cid] + 1, sampled_rank_map[cid] + 1))

    rank_changes.sort(key=lambda x: x[1], reverse=True)

    for cid, change, full_rank, sampled_rank in rank_changes[:5]:
        print(f"   - Cluster {cid}: 排名变化 {change} 位 " +
              f"(全量: #{full_rank}, 采样: #{sampled_rank})")

    # 4. Top 5 聚类稳定性
    print(f"\n4. Top 5 聚类稳定性:")
    top5_full = full_rank_df['cluster_id'].head(5).tolist()
    top5_sampled = sampled_rank_df['cluster_id'].head(5).tolist()

    print(f"   - 全量数据Top 5: {top5_full}")
    print(f"   - 采样数据Top 5: {top5_sampled}")
    print(f"   - 重合聚类: {len(set(top5_full) & set(top5_sampled))} 个")

    # 5. 稀有聚类分析
    print(f"\n5. 稀有聚类分析:")
    rare_threshold = 0.5  # 小于0.5%的聚类
    rare_full = comparison_df[comparison_df['full_percentage'] < rare_threshold]
    rare_sampled = comparison_df[comparison_df['sampled_percentage'] < rare_threshold]

    print(f"   - 全量数据中稀有聚类: {len(rare_full)} 个 (< {rare_threshold}%)")
    print(f"   - 采样数据中稀有聚类: {len(rare_sampled)} 个 (< {rare_threshold}%)")

    # 6. 统计显著性
    print(f"\n6. 统计显著性:")
    from scipy import stats

    # 计算相关系数
    correlation = comparison_df['full_percentage'].corr(comparison_df['sampled_percentage'])
    print(f"   - 频率相关系数: {correlation:.3f}")

    # 计算平均相对误差
    mape = comparison_df['relative_diff_pct'].abs().mean()
    print(f"   - 平均相对误差: {mape:.1f}%")

def main():
    """主函数"""
    print("=== 全量数据 vs 采样数据聚类频率对比分析 ===")

    try:
        # 1. 加载数据
        print("\n步骤1: 加载聚类结果")
        full_stats, sampled_stats = load_clustering_results()

        if full_stats is None or sampled_stats is None:
            print("数据加载失败，退出分析")
            return

        # 2. 分析频率差异
        print("\n步骤2: 分析频率差异")
        comparison_df = analyze_frequency_differences(full_stats, sampled_stats)

        # 3. 创建可视化
        print("\n步骤3: 创建对比可视化")
        create_comparison_visualization(comparison_df)

        # 4. 打印关键发现
        print("\n步骤4: 生成分析报告")
        print_key_findings(comparison_df)

        # 5. 保存详细对比数据
        print("\n步骤5: 保存详细数据")
        comparison_df.to_csv('cluster_frequency_comparison.csv', index=False, encoding='utf-8')
        print("详细对比数据保存到: cluster_frequency_comparison.csv")

        print("\n=== 分析完成 ===")
        print("输出文件:")
        print("  - cluster_frequency_comparison.png")
        print("  - cluster_frequency_comparison.pdf")
        print("  - cluster_frequency_comparison.csv")

    except Exception as e:
        print(f"分析过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()