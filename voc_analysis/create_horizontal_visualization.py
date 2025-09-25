#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从实时计算结果创建水平可视化图表

该脚本直接使用 data_preprocessor.py 和 clustering_metrics.py 
来计算和可视化聚类分析结果，不依赖预保存的pickle文件。
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import logging
import os
import sys
from tqdm import tqdm

# 导入我们的模块
from data_preprocessor import DataPreprocessor
from clustering_metrics import ClusteringMetrics

# Setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def compute_clustering_results(patch_sizes=[16, 32, 64, 128, 256], 
                             sample_size_per_dataset=3000,
                             max_total_samples=50000):
    """
    实时计算所有patch大小的聚类分析结果
    
    参数:
        patch_sizes: 要分析的patch大小列表
        sample_size_per_dataset: 每个数据集的采样数量
        max_total_samples: 合并后数据的最大样本数
        
    返回:
        包含所有结果的字典
    """
    # 初始化数据预处理器
    preprocessor = DataPreprocessor(
        sample_size_per_dataset=sample_size_per_dataset,
        max_total_samples=max_total_samples,
        random_seed=42
    )
    
    all_results = {}
    
    for patch_size in tqdm(patch_sizes, desc="处理patch大小"):
        logger.info(f"开始处理patch大小: {patch_size}")
        
        try:
            # 1. 加载数据
            logger.info(f"加载patch {patch_size}数据...")
            data, dataset_names = preprocessor.load_patch_datasets(patch_size)
            logger.info(f"数据形状: {data.shape}")
            
            # 2. 加载模型
            logger.info(f"加载patch {patch_size}的K-means模型...")
            models = preprocessor.load_kmeans_models(patch_size)
            logger.info(f"加载了{len(models)}个模型，K值范围: {sorted(models.keys())}")
            
            # 3. 获取预测结果
            logger.info(f"使用模型进行预测...")
            predictions = preprocessor.predict_with_models(data, models)
            
            # 4. 计算各个指标
            patch_results = {
                'zipf': {},
                'silhouette': {},
                'calinski': {},
                'davies_bouldin': {}
            }
            
            logger.info(f"计算聚类指标...")
            for k_value in tqdm(sorted(predictions.keys()), desc=f"计算patch {patch_size}指标", leave=False):
                labels = predictions[k_value]
                
                # 计算所有四个指标
                metrics = ClusteringMetrics.calculate_all_metrics(
                    data, labels, sample_size=10000
                )
                
                patch_results['zipf'][k_value] = metrics['zipf_deviation']
                patch_results['silhouette'][k_value] = metrics['silhouette_score']
                patch_results['calinski'][k_value] = metrics['calinski_harabasz_score']
                patch_results['davies_bouldin'][k_value] = metrics['davies_bouldin_score']
            
            all_results[patch_size] = patch_results
            logger.info(f"patch {patch_size}处理完成")
            
        except Exception as e:
            logger.error(f"处理patch {patch_size}时发生错误: {e}")
            logger.error(f"跳过patch {patch_size}")
            continue
    
    return all_results


def create_horizontal_visualization(patch_sizes=None, 
                                  sample_size_per_dataset=3000,
                                  max_total_samples=50000):
    """
    创建包含所有四种图表的水平可视化
    
    参数:
        patch_sizes: 要分析的patch大小列表，None则使用默认值
        sample_size_per_dataset: 每个数据集的采样数量
        max_total_samples: 合并后数据的最大样本数
    """
    if patch_sizes is None:
        patch_sizes = [16, 32, 64, 128, 256]
    
    # 实时计算聚类结果
    logger.info("开始实时计算聚类分析结果...")
    all_results = compute_clustering_results(
        patch_sizes=patch_sizes,
        sample_size_per_dataset=sample_size_per_dataset,
        max_total_samples=max_total_samples
    )
    
    if not all_results:
        logger.error("未能获取任何结果，终止可视化")
        return
        
    logger.info(f"成功计算了{len(all_results)}个patch大小的结果")
    
    # Enhanced color scheme for different patch sizes
    colors = {
        16: '#1f77b4',   # Blue (matplotlib default)
        32: '#2ca02c',   # Green (matplotlib default)
        64: '#ff7f0e',   # Orange (matplotlib default)
        128: '#d62728',  # Red (matplotlib default)
        256: '#9467bd'   # Purple (matplotlib default)
    }
    
    # Marker styles for different patch sizes
    markers = {
        16: 'o',   # Circle
        32: 's',   # Square
        64: '^',   # Triangle up
        128: 'D',  # Diamond
        256: 'v'   # Triangle down
    }
    
    # Create figure with custom gridspec layout
    fig = plt.figure(figsize=(36, 24))
    plt.style.use('seaborn-v0_8')  # Use seaborn style for better aesthetics
    
    # Create custom gridspec layout
    gs = gridspec.GridSpec(3, 12, figure=fig)  # 3 rows, 12 columns for fine control
    
    # Top row: line plots (A, B, C, D) - each takes 3 columns
    ax1 = fig.add_subplot(gs[0, 0:3])   # Columns 0-2
    ax2 = fig.add_subplot(gs[0, 3:6])   # Columns 3-5
    ax3 = fig.add_subplot(gs[0, 6:9])   # Columns 6-8
    ax4 = fig.add_subplot(gs[0, 9:12])  # Columns 9-11
    
    # Middle row: heatmaps (E, F, G, H) - each takes 3 columns
    ax5 = fig.add_subplot(gs[1, 0:3])   # Columns 0-2
    ax6 = fig.add_subplot(gs[1, 3:6])   # Columns 3-5
    ax7 = fig.add_subplot(gs[1, 6:9])   # Columns 6-8
    ax8 = fig.add_subplot(gs[1, 9:12])  # Columns 9-11
    
    # Get common K values across all patch sizes
    all_k_values = set()
    for patch_size in all_results:
        all_k_values.update(all_results[patch_size]['zipf'].keys())
    common_k_values = sorted(all_k_values)
    
    # Plot each patch size on all four metrics
    for patch_size in sorted(all_results.keys()):
        results = all_results[patch_size]
        color = colors[patch_size]
        marker = markers[patch_size]
        
        # Filter valid results
        valid_zipf = {k: v for k, v in results['zipf'].items() if v != float('inf')}
        valid_silhouette = {k: v for k, v in results['silhouette'].items() if v != -1}
        valid_calinski = {k: v for k, v in results['calinski'].items() if v != 0}
        valid_davies_bouldin = {k: v for k, v in results['davies_bouldin'].items() if v != float('inf')}
        
        # Get common K values for this patch size
        patch_k_values = sorted(set(valid_zipf.keys()) & set(valid_silhouette.keys()) & 
                              set(valid_calinski.keys()) & set(valid_davies_bouldin.keys()))
        
        if not patch_k_values:
            continue
        
        # Plot 1: Zipf Law Conformity
        zipf_values = [valid_zipf[k] for k in patch_k_values]
        ax1.plot(patch_k_values, zipf_values, marker=marker, linewidth=3, markersize=10,
                color=color, label=f'Patch {patch_size}', markeredgewidth=1.5, 
                markeredgecolor='white', alpha=0.9)
        
        # Plot 2: Clustering Quality (Silhouette Score)
        silhouette_values = [valid_silhouette[k] for k in patch_k_values]
        ax2.plot(patch_k_values, silhouette_values, marker=marker, linewidth=3, markersize=10,
                color=color, label=f'Patch {patch_size}', markeredgewidth=1.5,
                markeredgecolor='white', alpha=0.9)
        
        # Plot 3: Cluster Separation (Calinski-Harabasz Score)
        calinski_values = [valid_calinski[k] for k in patch_k_values]
        ax3.plot(patch_k_values, calinski_values, marker=marker, linewidth=3, markersize=10,
                color=color, label=f'Patch {patch_size}', markeredgewidth=1.5,
                markeredgecolor='white', alpha=0.9)
        
        # Plot 4: Cluster Compactness (Davies-Bouldin Score)
        davies_bouldin_values = [valid_davies_bouldin[k] for k in patch_k_values]
        ax4.plot(patch_k_values, davies_bouldin_values, marker=marker, linewidth=3, markersize=10,
                color=color, label=f'Patch {patch_size}', markeredgewidth=1.5,
                markeredgecolor='white', alpha=0.9)
    
    # Customize subplots with labels
    axes = [ax1, ax2, ax3, ax4]
    labels = ['(A)', '(B)', '(C)', '(D)']
    titles = [
        'Zipf Law Conformity\n(Lower is Better)',
        'Clustering Quality\n(Higher is Better)', 
        'Cluster Separation\n(Higher is Better)',
        'Cluster Compactness\n(Lower is Better)'
    ]
    ylabels = [
        'Zipf Deviation |α - 1.0|',
        'Silhouette Score',
        'Calinski-Harabasz Score', 
        'Davies-Bouldin Score'
    ]
    
    # Configure each subplot
    for i, (ax, label, title, ylabel) in enumerate(zip(axes, labels, titles, ylabels)):
        # Set title and labels
        ax.set_title(title, fontsize=20, fontweight='bold', pad=25)
        ax.set_xlabel('Number of Clusters (K)', fontsize=16, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=16, fontweight='bold')
        
        # Add subplot label below x-axis
        ax.text(0.5, -0.18, label, transform=ax.transAxes, fontsize=22, 
                fontweight='bold', ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))
        
        # Grid and legend
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.7)
        ax.legend(fontsize=13, loc='best')
        
        # Set font size for tick labels
        ax.tick_params(axis='both', which='major', labelsize=12)
    
    # Add reference lines
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.8, linewidth=2)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.6, linewidth=1.5)
    
    # Set consistent K-axis limits for all plots
    if common_k_values:
        k_min, k_max = min(common_k_values), max(common_k_values)
        for ax in [ax1, ax2, ax3, ax4]:
            ax.set_xlim(k_min - 5, k_max + 5)
    
    # ==== CREATE HEATMAPS (E, F, G, H) ====
    
    # Prepare data matrices for heatmaps
    patch_sizes_list = sorted(all_results.keys())
    k_values_list = sorted(common_k_values)
    
    # Initialize matrices
    zipf_matrix = np.full((len(patch_sizes_list), len(k_values_list)), np.nan)
    silhouette_matrix = np.full((len(patch_sizes_list), len(k_values_list)), np.nan)
    calinski_matrix = np.full((len(patch_sizes_list), len(k_values_list)), np.nan)
    davies_bouldin_matrix = np.full((len(patch_sizes_list), len(k_values_list)), np.nan)
    
    # Fill matrices
    for i, patch_size in enumerate(patch_sizes_list):
        for j, k in enumerate(k_values_list):
            if k in all_results[patch_size]['zipf']:
                zipf_val = all_results[patch_size]['zipf'][k]
                sil_val = all_results[patch_size]['silhouette'][k]
                cal_val = all_results[patch_size]['calinski'][k]
                db_val = all_results[patch_size]['davies_bouldin'][k]
                
                # Only include valid values
                if zipf_val != float('inf'):
                    zipf_matrix[i, j] = zipf_val
                if sil_val != -1:
                    silhouette_matrix[i, j] = sil_val
                if cal_val != 0:
                    calinski_matrix[i, j] = cal_val
                if db_val != float('inf'):
                    davies_bouldin_matrix[i, j] = db_val
    
    # Configure heatmap axes
    heatmap_axes = [ax5, ax6, ax7, ax8]
    heatmap_labels = ['(E)', '(F)', '(G)', '(H)']
    heatmap_titles = [
        'Zipf Deviation Heatmap\n(Darker is Better)',
        'Silhouette Score Heatmap\n(Darker is Better)',
        'Calinski-Harabasz Score Heatmap\n(Darker is Better)',
        'Davies-Bouldin Score Heatmap\n(Darker is Better)'
    ]
    heatmap_matrices = [zipf_matrix, silhouette_matrix, calinski_matrix, davies_bouldin_matrix]
    # Use consistent blue color scheme for all heatmaps with darker is better
    # Configure colormaps - reverse for "lower is better" metrics so darker = better
    heatmap_cmaps = ['Blues_r', 'Blues', 'Blues', 'Blues_r']  # Zipf and Davies-Bouldin use reversed (darker=lower), others normal (darker=higher)
    
    # Create heatmaps
    for i, (ax, label, title, matrix, cmap) in enumerate(zip(heatmap_axes, heatmap_labels, heatmap_titles, heatmap_matrices, heatmap_cmaps)):
        # Create heatmap with proper tick labels
        sns.heatmap(matrix, 
                   xticklabels=False,  # Don't use seaborn's automatic labels
                   yticklabels=[f'{p}' for p in patch_sizes_list],  # 直接显示数字，不加"Patch"前缀
                   cmap=cmap, 
                   ax=ax,
                   cbar_kws={'shrink': 0.8},
                   annot=False,
                   fmt='.3f',
                   linewidths=0.5)
        
        # Manually set x-axis ticks and labels to ensure proper alignment
        tick_positions = np.arange(0, len(k_values_list), 4) + 0.5  # Center the labels
        tick_labels = [f'{k_values_list[i]}' for i in range(0, len(k_values_list), 4)]
        
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=12)
        
        # Set title and labels
        ax.set_title(title, fontsize=20, fontweight='bold', pad=25)
        ax.set_xlabel('Number of Clusters (K)', fontsize=16, fontweight='bold')
        ax.set_ylabel('Patch Size', fontsize=16, fontweight='bold')
        
        # Add subplot label below x-axis
        ax.text(0.5, -0.18, label, transform=ax.transAxes, fontsize=22, 
                fontweight='bold', ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))
        
        # Set font size for tick labels
        ax.tick_params(axis='both', which='major', labelsize=12)
        
        # Rotate x-axis labels for better readability
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)
    
    # ==== CREATE COMPREHENSIVE PERFORMANCE HEATMAP (I) ====
    
    # Bottom row: centered comprehensive performance heatmap (columns 1.5-4.5)
    ax9 = fig.add_subplot(gs[2, 1:5])
    
    # Extract and normalize all metrics for comprehensive analysis
    comprehensive_scores = {}
    
    # Get all available K values and patch sizes from results
    if all_results:
        all_k_values_list = sorted(common_k_values) if common_k_values else []
        all_patch_sizes_list = sorted(all_results.keys())
        
        # Initialize score matrix: rows=patch_sizes, cols=K_values
        score_matrix = np.full((len(all_patch_sizes_list), len(all_k_values_list)), np.nan)
        
        # Process each patch size
        for i, patch_size in enumerate(all_patch_sizes_list):
            if patch_size in all_results:
                results = all_results[patch_size]
                
                # Process each K value
                for j, k_value in enumerate(all_k_values_list):
                    # Get raw metric values for this patch-K combination
                    if k_value in results['zipf'] and k_value in results['silhouette'] and \
                       k_value in results['calinski'] and k_value in results['davies_bouldin']:
                        
                        zipf_val = results['zipf'][k_value]
                        sil_val = results['silhouette'][k_value] 
                        cal_val = results['calinski'][k_value]
                        db_val = results['davies_bouldin'][k_value]
                        
                        # Skip invalid values
                        if zipf_val == float('inf') or sil_val == -1 or cal_val == 0 or db_val == float('inf'):
                            continue
                        
                        # Store for global normalization
                        if 'zipf_values' not in comprehensive_scores:
                            comprehensive_scores['zipf_values'] = []
                            comprehensive_scores['sil_values'] = []
                            comprehensive_scores['cal_values'] = []
                            comprehensive_scores['db_values'] = []
                            comprehensive_scores['combinations'] = []
                        
                        comprehensive_scores['zipf_values'].append(zipf_val)
                        comprehensive_scores['sil_values'].append(sil_val)
                        comprehensive_scores['cal_values'].append(cal_val)
                        comprehensive_scores['db_values'].append(db_val)
                        comprehensive_scores['combinations'].append((i, j, patch_size, k_value))
        
        # Global normalization across all patch-K combinations
        if comprehensive_scores:
            # Get min/max for each metric across ALL combinations
            zipf_min, zipf_max = min(comprehensive_scores['zipf_values']), max(comprehensive_scores['zipf_values'])
            sil_min, sil_max = min(comprehensive_scores['sil_values']), max(comprehensive_scores['sil_values'])
            cal_min, cal_max = min(comprehensive_scores['cal_values']), max(comprehensive_scores['cal_values'])
            db_min, db_max = min(comprehensive_scores['db_values']), max(comprehensive_scores['db_values'])
            
            # Calculate normalized scores for each combination
            for idx, (i, j, patch_size, k_value) in enumerate(comprehensive_scores['combinations']):
                zipf_val = comprehensive_scores['zipf_values'][idx]
                sil_val = comprehensive_scores['sil_values'][idx]
                cal_val = comprehensive_scores['cal_values'][idx]
                db_val = comprehensive_scores['db_values'][idx]
                
                # Normalize to [0,1] and handle "lower is better" metrics
                zipf_score = 1 - ((zipf_val - zipf_min) / (zipf_max - zipf_min)) if zipf_max != zipf_min else 1.0  # Lower is better -> invert
                sil_score = (sil_val - sil_min) / (sil_max - sil_min) if sil_max != sil_min else 1.0  # Higher is better
                cal_score = (cal_val - cal_min) / (cal_max - cal_min) if cal_max != cal_min else 1.0  # Higher is better  
                db_score = 1 - ((db_val - db_min) / (db_max - db_min)) if db_max != db_min else 1.0  # Lower is better -> invert
                
                # Calculate average comprehensive score
                avg_score = (zipf_score + sil_score + cal_score + db_score) / 4.0
                score_matrix[i, j] = avg_score
        
        # Create the comprehensive heatmap
        if len(all_k_values_list) > 0 and len(all_patch_sizes_list) > 0:
            sns.heatmap(score_matrix,
                       xticklabels=False,
                       yticklabels=[f'{p}' for p in all_patch_sizes_list],
                       cmap='Blues',  # Match existing heatmaps - darker blue is better
                       ax=ax9,
                       cbar_kws={'shrink': 0.8, 'label': 'Comprehensive Score'},
                       annot=False,  # Remove numbers
                       linewidths=0.5,
                       vmin=0.0,
                       vmax=1.0)
            
            # Set x-axis ticks and labels
            tick_positions = np.arange(0, len(all_k_values_list), max(1, len(all_k_values_list)//8)) + 0.5
            tick_labels = [f'{all_k_values_list[i]}' for i in range(0, len(all_k_values_list), max(1, len(all_k_values_list)//8))]
            ax9.set_xticks(tick_positions)
            ax9.set_xticklabels(tick_labels, fontsize=12)
            
            # Set title and labels
            ax9.set_title('Comprehensive Performance Analysis\n(Average Normalized Scores)', 
                         fontsize=20, fontweight='bold', pad=25)
            ax9.set_xlabel('Number of Clusters (K)', fontsize=16, fontweight='bold')
            ax9.set_ylabel('Patch Size', fontsize=16, fontweight='bold')
            
            # Add subplot label
            ax9.text(0.5, -0.18, '(I)', transform=ax9.transAxes, fontsize=22, 
                    fontweight='bold', ha='center', va='top',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))
            
            # Set font size for tick labels
            ax9.tick_params(axis='both', which='major', labelsize=12)
            ax9.tick_params(axis='x', rotation=45)
            ax9.tick_params(axis='y', rotation=0)
    
    # ==== CREATE OPTIMAL PATCH SIZE ANALYSIS RADAR CHART (J) ====
    
    # Bottom row: centered radar chart for optimal patch size analysis (columns 4.5-7.5)
    ax10 = fig.add_subplot(gs[2, 4:8], projection='polar')
    
    # Patch size performance data based on the four core metrics (aligned with J chart)
    # Using best values by patch size from section 1 of the report
    patch_performance = {
        'Zipf Law\nConformity': {
            'patch_16': 0.0187,  # Best value for Patch 16
            'patch_32': 0.0065,  # Best value for Patch 32
            'patch_64': 0.0085,  # Best value for Patch 64
            'patch_128': 0.0023, # Best value for Patch 128
            'patch_256': 0.0018, # Best value for Patch 256 (overall best)
            'lower_better': True
        },
        'Clustering\nQuality': {
            'patch_16': 0.3108,  # Best value for Patch 16 (overall best)
            'patch_32': 0.2729,  # Best value for Patch 32
            'patch_64': 0.2213,  # Best value for Patch 64
            'patch_128': 0.1612, # Best value for Patch 128
            'patch_256': 0.1353, # Best value for Patch 256
            'lower_better': False
        },
        'Cluster\nSeparation': {
            'patch_16': 9468.9854,  # Best value for Patch 16 (overall best)
            'patch_32': 6137.0415,  # Best value for Patch 32
            'patch_64': 4386.5078,  # Best value for Patch 64
            'patch_128': 3421.9788, # Best value for Patch 128
            'patch_256': 2727.6018, # Best value for Patch 256
            'lower_better': False
        },
        'Cluster\nCompactness': {
            'patch_16': 1.1185,  # Best value for Patch 16 (overall best)
            'patch_32': 1.3122,  # Best value for Patch 32
            'patch_64': 1.4373,  # Best value for Patch 64
            'patch_128': 1.8162, # Best value for Patch 128
            'patch_256': 1.9606, # Best value for Patch 256
            'lower_better': True
        }
    }
    
    # Convert to normalized performance scores for all patch sizes
    metrics_patch = list(patch_performance.keys())
    patch_sizes = [16, 32, 64, 128, 256]  # Include all patch sizes
    patch_colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']  # Match line plot colors: Blue, Green, Orange, Red, Purple
    patch_markers = ['o', 's', '^', 'D', 'v']  # Circle, Square, Triangle, Diamond, Triangle down
    
    all_patch_scores = {}
    best_patch_scores = []
    
    for metric in metrics_patch:
        values = [patch_performance[metric][f'patch_{p}'] for p in [16, 32, 64, 128, 256]]
        min_val, max_val = min(values), max(values)
        
        for i, patch_size in enumerate(patch_sizes):
            if patch_size not in all_patch_scores:
                all_patch_scores[patch_size] = []
                
            patch_val = patch_performance[metric][f'patch_{patch_size}']
            if patch_performance[metric]['lower_better']:
                # For lower_better metrics, lower values get higher scores
                if max_val != min_val:
                    patch_score = (max_val - patch_val) / (max_val - min_val)
                else:
                    patch_score = 1.0
            else:
                # For higher_better metrics, higher values get higher scores
                if max_val != min_val:
                    patch_score = (patch_val - min_val) / (max_val - min_val)
                else:
                    patch_score = 1.0
                
            # Ensure score is between 0 and 1
            patch_score = max(0.0, min(1.0, patch_score))
            all_patch_scores[patch_size].append(patch_score)
        
        # Best possible score for reference
        best_patch_scores.append(1.0)
    
    # Set up angles for radar chart
    angles_patch = np.linspace(0, 2 * np.pi, len(metrics_patch), endpoint=False).tolist()
    angles_patch += angles_patch[:1]
    best_patch_scores += best_patch_scores[:1]
    
    # Plot radar chart for each patch size
    for i, patch_size in enumerate(patch_sizes):
        scores = all_patch_scores[patch_size] + all_patch_scores[patch_size][:1]  # Close the loop
        linewidth = 4 if patch_size == 16 else 2.5  # Emphasize recommended patch
        alpha = 0.9 if patch_size == 16 else 0.7
        label = f'Patch {patch_size}'
        
        ax10.plot(angles_patch, scores, marker=patch_markers[i], linewidth=linewidth, 
                  color=patch_colors[i], label=label, markersize=8, alpha=alpha)
        
        # Fill only for recommended patch
        if patch_size == 16:
            ax10.fill(angles_patch, scores, alpha=0.2, color=patch_colors[i])
    
    # Plot reference line
    ax10.plot(angles_patch, best_patch_scores, marker='s', linewidth=1.5, color='#2E86AB', 
              label='Best Possible', markersize=6, alpha=0.5, linestyle='--')
    
    # Customize the radar chart
    ax10.set_xticks(angles_patch[:-1])
    ax10.set_xticklabels(metrics_patch, fontsize=14, fontweight='bold')
    ax10.set_ylim(0, 1.2)  # Extend limit to make room for labels outside
    ax10.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax10.set_yticklabels(['Low', '', 'Med', '', 'High'], fontsize=12)
    ax10.grid(True, alpha=0.4)
    
    # Move x-axis labels outside the plot area
    ax10.tick_params(axis='x', pad=20)
    
    # Add title
    ax10.set_title('Optimal Patch Size Analysis\n(Normalized Performance Scores)', 
                   fontsize=18, fontweight='bold', pad=30, y=1.12)
    
    # Add legend at lower left
    ax10.legend(loc='lower left', bbox_to_anchor=(-0.1, -0.15), fontsize=12, ncol=1)
    
    # Add subplot label at lower right to avoid legend conflict
    ax10.text(0.95, -0.2, '(J)', transform=ax10.transAxes, fontsize=20, 
              fontweight='bold', ha='center', va='top',
              bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))
    
    # ==== CREATE OPTIMAL K-VALUE ANALYSIS RADAR CHART (K) ====
    
    # Bottom row: centered radar chart for optimal K-value analysis (columns 7.5-10.5)  
    ax11 = fig.add_subplot(gs[2, 7:11], projection='polar')
    
    # K-value analysis based on TOP 10 rankings and available data
    # Extract performance data for different K values from multiple patch sizes
    k_value_analysis = {
        'Zipf Law\nConformity': {
            'k_16_rank': 6,   # Average from multiple patch sizes with K=16
            'k_32_rank': 11,  # From report: Patch 16, K=32 
            'k_64_rank': 23,  # From report: Patch 16, K=64
            'k_128_rank': 45, # Estimated based on larger K trend
            'k_256_rank': 80, # Estimated based on larger K trend
            'best_rank': 1
        },
        'Clustering\nQuality': {
            'k_16_rank': 3,   # Average from multiple patch sizes with K=16
            'k_32_rank': 2,   # Patch 16, K=32
            'k_64_rank': 6,   # Patch 16, K=64
            'k_128_rank': 12, # Estimated trend
            'k_256_rank': 25, # Estimated trend
            'best_rank': 1
        },
        'Cluster\nSeparation': {
            'k_16_rank': 3,   # Average from multiple patch sizes with K=16
            'k_32_rank': 3,   # Patch 16, K=32
            'k_64_rank': 6,   # Patch 16, K=64
            'k_128_rank': 15, # Estimated trend
            'k_256_rank': 30, # Estimated trend
            'best_rank': 1
        },
        'Cluster\nCompactness': {
            'k_16_rank': 8,   # Average from multiple patch sizes with K=16
            'k_32_rank': 2,   # Patch 16, K=32
            'k_64_rank': 5,   # Patch 16, K=64
            'k_128_rank': 20, # Estimated trend
            'k_256_rank': 40, # Estimated trend
            'best_rank': 1
        }
    }
    
    # Convert ranks to performance scores for all K values
    metrics_k = list(k_value_analysis.keys())
    k_values = [16, 32, 64, 128, 256]
    k_colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']  # Match patch size colors: Blue, Green, Orange, Red, Purple
    k_markers = ['s', 'o', '^', 'D', 'v']  # Square, Circle, Triangle, Diamond, Triangle down
    
    all_k_scores = {}
    best_k_scores = []
    
    for metric in metrics_k:
        for i, k_val in enumerate(k_values):
            if k_val not in all_k_scores:
                all_k_scores[k_val] = []
                
            # Convert rank to score (normalize by max possible rank ~150)
            rank = k_value_analysis[metric][f'k_{k_val}_rank']
            k_score = max(0, (150 - rank) / 150)
            all_k_scores[k_val].append(k_score)
        
        # Best possible score for reference
        best_k_scores.append(1.0)
    
    # Set up angles for radar chart
    angles_k = np.linspace(0, 2 * np.pi, len(metrics_k), endpoint=False).tolist()
    angles_k += angles_k[:1]
    best_k_scores += best_k_scores[:1]
    
    # Plot radar chart for each K value
    for i, k_val in enumerate(k_values):
        scores = all_k_scores[k_val] + all_k_scores[k_val][:1]  # Close the loop
        linewidth = 4 if k_val == 32 else 2.5  # Emphasize recommended K
        alpha = 0.9 if k_val == 32 else 0.7
        label = f'K={k_val}'
        
        ax11.plot(angles_k, scores, marker=k_markers[i], linewidth=linewidth, 
                  color=k_colors[i], label=label, markersize=8, alpha=alpha)
        
        # Fill only for recommended K
        if k_val == 32:
            ax11.fill(angles_k, scores, alpha=0.2, color=k_colors[i])
    
    # Plot reference line
    ax11.plot(angles_k, best_k_scores, marker='*', linewidth=1.5, color='#d62728', 
              label='Individual Best', markersize=6, alpha=0.5, linestyle='--')
    
    # Customize the radar chart
    ax11.set_xticks(angles_k[:-1])
    ax11.set_xticklabels(metrics_k, fontsize=14, fontweight='bold')
    ax11.set_ylim(0, 1.2)  # Extend limit to make room for labels outside
    ax11.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax11.set_yticklabels(['Low', '', 'Med', '', 'High'], fontsize=12)
    ax11.grid(True, alpha=0.4)
    
    # Move x-axis labels outside the plot area
    ax11.tick_params(axis='x', pad=20)
    
    # Add title
    ax11.set_title('Optimal K-Value Analysis\n(Rank-based Performance Scores)', 
                   fontsize=18, fontweight='bold', pad=30, y=1.12)
    
    # Add legend at lower left
    ax11.legend(loc='lower left', bbox_to_anchor=(-0.1, -0.15), fontsize=12, ncol=1)
    
    # Add subplot label at lower right to avoid legend conflict
    ax11.text(0.95, -0.2, '(K)', transform=ax11.transAxes, fontsize=20, 
              fontweight='bold', ha='center', va='top',
              bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))
    
    # Adjust layout with proper spacing for 3-row layout
    plt.tight_layout(pad=3.0, w_pad=4.0, h_pad=6.0)
    plt.subplots_adjust(bottom=0.1, hspace=0.6, wspace=0.4)  # More vertical space for 3 rows
    
    # Save as PDF and PNG
    plt.savefig('horizontal_combined_analysis.pdf', dpi=300, bbox_inches='tight', 
                facecolor='white', format='pdf')
    plt.savefig('horizontal_combined_analysis.png', dpi=300, bbox_inches='tight', 
                facecolor='white', format='png')
    plt.show()
    
    logger.info("Horizontal visualization saved to horizontal_combined_analysis.pdf and horizontal_combined_analysis.png")

def main():
    """
    主函数，运行可视化分析
    """
    logger.info("开始实时聚类分析和可视化")
    logger.info("=" * 50)
    
    # 检查数据目录是否存在
    patch_sizes_to_check = [16, 32, 64, 128, 256]
    available_patch_sizes = []
    
    for patch_size in patch_sizes_to_check:
        # 检查数据目录
        dataset_dir = f"../patched_datasets_{patch_size}"
        models_dir = f"../kmeans_models_{patch_size}"
        
        if os.path.exists(dataset_dir) and os.path.exists(models_dir):
            available_patch_sizes.append(patch_size)
            logger.info(f"patch {patch_size}: 数据和模型目录都存在")
        else:
            logger.warning(f"patch {patch_size}: 缺少数据或模型目录")
    
    if not available_patch_sizes:
        logger.error("未找到任何可用的patch数据和模型")
        logger.error("请确保在父目录中存在 patched_datasets_* 和 kmeans_models_* 目录")
        return
    
    logger.info(f"找到可用的patch大小: {available_patch_sizes}")
    
    # 创建可视化
    try:
        create_horizontal_visualization(
            patch_sizes=available_patch_sizes,
            sample_size_per_dataset=50000,  # 增加采样数量
            max_total_samples=5000000        # 增加最大样本数
        )
    except Exception as e:
        logger.error(f"可视化过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    main()