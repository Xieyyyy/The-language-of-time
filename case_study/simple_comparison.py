#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
简化版聚类频率对比分析
"""

import pickle
import numpy as np
import pandas as pd

def main():
    print("=== 全量数据 vs 采样数据聚类频率对比分析 ===")

    # 加载数据
    with open('clustering_results.pkl', 'rb') as f:
        full_results = pickle.load(f)
    with open('case_study/clustering_results_sampled.pkl', 'rb') as f:
        sampled_results = pickle.load(f)

    full_stats = full_results['analysis_results']['cluster_stats']
    sampled_stats = sampled_results['analysis_results']['cluster_stats']

    full_total = full_results['analysis_results']['total_samples']
    sampled_total = sampled_results['analysis_results']['total_samples']

    print(f"全量数据: {full_total:,} 样本")
    print(f"采样数据: {sampled_total:,} 样本")
    print(f"采样比例: {sampled_total/full_total*100:.2f}%")
    print()

    # 创建对比数据
    comparison_data = []
    for cluster_id in range(32):
        full_count = full_stats[cluster_id]['count']
        sampled_count = sampled_stats[cluster_id]['count']

        full_pct = (full_count / full_total) * 100
        sampled_pct = (sampled_count / sampled_total) * 100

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

    comparison_df = pd.DataFrame(comparison_data)

    # 按全量数据排序
    full_sorted = comparison_df.sort_values('full_count', ascending=False)
    sampled_sorted = comparison_df.sort_values('sampled_count', ascending=False)

    print("=== 关键发现 ===")
    print()

    # 1. 前10个聚类对比
    print("1. 前10个聚类频率对比:")
    print("全量数据排名 | 聚类ID | 全量% | 采样% | 差异%")
    print("-" * 50)
    for i, (_, row) in enumerate(full_sorted.head(10).iterrows()):
        print(f"    {i+1:2d}       |  {int(row['cluster_id']):2d}   | {row['full_percentage']:5.2f} | {row['sampled_percentage']:5.2f} | {row['percentage_diff']:+5.2f}")

    print()
    print("采样数据排名 | 聚类ID | 全量% | 采样% | 差异%")
    print("-" * 50)
    for i, (_, row) in enumerate(sampled_sorted.head(10).iterrows()):
        print(f"    {i+1:2d}       |  {int(row['cluster_id']):2d}   | {row['full_percentage']:5.2f} | {row['sampled_percentage']:5.2f} | {row['percentage_diff']:+5.2f}")

    print()
    print("2. 频率差异最大的5个聚类:")
    largest_diff = comparison_df.loc[comparison_df['percentage_diff'].abs().nlargest(5).index]
    for idx, row in largest_diff.iterrows():
        print(f"   Cluster {int(row['cluster_id'])}: {row['percentage_diff']:+.2f}% " +
              f"(全量: {row['full_percentage']:.2f}%, 采样: {row['sampled_percentage']:.2f}%)")

    print()
    print("3. Top 5 重合度分析:")
    top5_full = set(full_sorted.head(5)['cluster_id'])
    top5_sampled = set(sampled_sorted.head(5)['cluster_id'])
    intersection = top5_full & top5_sampled

    print(f"   全量数据Top 5: {sorted(top5_full)}")
    print(f"   采样数据Top 5: {sorted(top5_sampled)}")
    print(f"   重合聚类: {sorted(intersection)} ({len(intersection)}个)")

    print()
    print("4. 排名变化分析:")
    full_rank_map = {cid: i for i, cid in enumerate(full_sorted['cluster_id'])}
    sampled_rank_map = {cid: i for i, cid in enumerate(sampled_sorted['cluster_id'])}

    rank_changes = []
    for cid in range(32):
        rank_change = abs(full_rank_map[cid] - sampled_rank_map[cid])
        rank_changes.append((cid, rank_change, full_rank_map[cid] + 1, sampled_rank_map[cid] + 1))

    rank_changes.sort(key=lambda x: x[1], reverse=True)

    print("   排名变化最大的5个聚类:")
    for cid, change, full_rank, sampled_rank in rank_changes[:5]:
        print(f"   Cluster {cid}: 排名变化 {change} 位 (全量: #{full_rank}, 采样: #{sampled_rank})")

    print()
    print("5. 统计显著性:")
    correlation = comparison_df['full_percentage'].corr(comparison_df['sampled_percentage'])
    mape = comparison_df['relative_diff_pct'].abs().mean()

    print(f"   频率相关系数: {correlation:.3f}")
    print(f"   平均相对误差: {mape:.1f}%")

    # 保存详细数据
    comparison_df.to_csv('cluster_frequency_comparison_detailed.csv', index=False, encoding='utf-8')
    print(f"\n详细数据已保存到: cluster_frequency_comparison_detailed.csv")

if __name__ == "__main__":
    main()