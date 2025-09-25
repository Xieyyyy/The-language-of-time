import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from collections import defaultdict, Counter
import random
from itertools import combinations
import pandas as pd
from scipy import stats
import networkx as nx

def load_datasets_and_sample(data_dir, n_samples=30000):
    """
    Load all datasets from patched_datasets_256 and randomly sample n_samples from each
    """
    datasets = []
    dataset_files = list(Path(data_dir).glob('*.npy'))
    
    print(f"Found {len(dataset_files)} dataset files")
    
    for file_path in dataset_files:
        print(f"Loading {file_path.name}...")
        data = np.load(file_path)
        print(f"  Original shape: {data.shape}")
        
        # Randomly sample n_samples
        if len(data) >= n_samples:
            indices = random.sample(range(len(data)), n_samples)
            sampled_data = data[indices]
        else:
            # If dataset has fewer than n_samples, use all data
            sampled_data = data
            print(f"  Warning: Dataset has only {len(data)} samples, using all")
        
        datasets.append(sampled_data)
        print(f"  Sampled shape: {sampled_data.shape}")
    
    # Combine all datasets
    combined_data = np.concatenate(datasets, axis=0)
    print(f"Combined dataset shape: {combined_data.shape}")
    
    return combined_data

def sliding_window_sampling(data, window_size=32, step_size=32):
    """
    Apply sliding window sampling to the data
    """
    print(f"Applying sliding window with size={window_size}, step={step_size}")
    
    windowed_patches = []
    
    for sample in data:
        # sample shape: (256, 1) - each sample is a 256-length patch
        sample_1d = sample.flatten()  # Convert to 1D: (256,)
        
        # Apply sliding window
        for i in range(0, len(sample_1d) - window_size + 1, step_size):
            window = sample_1d[i:i + window_size]
            windowed_patches.append(window)
    
    windowed_data = np.array(windowed_patches)
    print(f"Windowed data shape: {windowed_data.shape}")
    
    return windowed_data

def map_to_cluster_ids(windowed_data, kmeans_model_path):
    """
    Use the pre-trained kmeans model to map patches to cluster IDs
    """
    print(f"Loading kmeans model from {kmeans_model_path}")
    
    with open(kmeans_model_path, 'rb') as f:
        kmeans_model = pickle.load(f)
    
    print(f"Model loaded with {kmeans_model.n_clusters} clusters")
    
    # Predict cluster IDs
    cluster_ids = kmeans_model.predict(windowed_data)
    print(f"Mapped {len(cluster_ids)} patches to cluster IDs")
    print(f"Cluster ID range: {cluster_ids.min()} to {cluster_ids.max()}")
    
    return cluster_ids

def extract_ngrams(sequence, n):
    """
    Extract n-grams from a sequence
    """
    ngrams = []
    for i in range(len(sequence) - n + 1):
        ngram = tuple(sequence[i:i+n])
        ngrams.append(ngram)
    return ngrams

def calculate_ngram_statistics(cluster_ids, max_n=5):
    """
    Calculate n-gram statistics for n=2,3,4,5
    """
    print("Calculating n-gram statistics...")
    
    ngram_stats = {}
    
    for n in range(2, max_n + 1):
        print(f"Processing {n}-grams...")
        
        # Extract n-grams
        ngrams = extract_ngrams(cluster_ids, n)
        
        # Count frequency
        ngram_counts = Counter(ngrams)
        total_ngrams = len(ngrams)
        
        # Calculate statistics
        unique_ngrams = len(ngram_counts)
        most_common = ngram_counts.most_common(10)
        
        # Calculate entropy (diversity measure)
        frequencies = np.array(list(ngram_counts.values()))
        probabilities = frequencies / total_ngrams
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        
        # Calculate repetition rate (how often patterns repeat)
        repetition_rate = 1 - (unique_ngrams / total_ngrams)
        
        # Calculate coverage (how many different patterns we see)
        theoretical_max = len(np.unique(cluster_ids)) ** n
        coverage = unique_ngrams / theoretical_max
        
        ngram_stats[n] = {
            'ngrams': ngrams,
            'counts': ngram_counts,
            'total_count': total_ngrams,
            'unique_count': unique_ngrams,
            'most_common': most_common,
            'entropy': entropy,
            'repetition_rate': repetition_rate,
            'coverage': coverage,
            'theoretical_max': theoretical_max
        }
        
        print(f"  {n}-gram summary:")
        print(f"    Total: {total_ngrams}")
        print(f"    Unique: {unique_ngrams}")
        print(f"    Entropy: {entropy:.3f}")
        print(f"    Repetition rate: {repetition_rate:.3f}")
        print(f"    Coverage: {coverage:.3f}")
    
    return ngram_stats

def create_comprehensive_visualization(ngram_stats, cluster_ids, save_dir):
    """
    Create comprehensive visualization of n-gram analysis
    """
    print("Creating comprehensive visualization...")
    
    # Set up the figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # Create a 3x4 grid layout
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 0.8], width_ratios=[1, 1, 1, 1, 1])
    
    # 1. N-gram statistics comparison (top row, spans 3 columns)
    ax1 = fig.add_subplot(gs[0, :3])
    metrics = ['entropy', 'repetition_rate', 'coverage']
    metric_labels = ['Entropy (bits)', 'Repetition Rate', 'Coverage']
    n_values = [2, 3, 4, 5]
    
    x = np.arange(len(n_values))
    width = 0.25
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [ngram_stats[n][metric] for n in n_values]
        ax1.bar(x + i*width, values, width, label=label, color=color, alpha=0.8)
    
    ax1.set_xlabel('N-gram Size', fontsize=12)
    ax1.set_ylabel('Value', fontsize=12)
    ax1.set_title('N-gram Pattern Analysis Metrics', fontsize=14, fontweight='bold')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([f'{n}-gram' for n in n_values])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Most frequent patterns for each n-gram (top right)
    ax2 = fig.add_subplot(gs[0, 3:])
    
    # Create a text visualization of most common patterns
    y_pos = 0.9
    ax2.text(0.5, y_pos, 'Most Frequent Patterns', ha='center', va='top', 
             fontsize=12, fontweight='bold', transform=ax2.transAxes)
    y_pos -= 0.15
    
    for n in [2, 3, 4, 5]:
        ax2.text(0.1, y_pos, f'{n}-grams:', ha='left', va='top', 
                 fontsize=10, fontweight='bold', transform=ax2.transAxes)
        y_pos -= 0.08
        
        for pattern, count in ngram_stats[n]['most_common'][:3]:
            pattern_str = '→'.join(map(str, pattern))
            ax2.text(0.15, y_pos, f'{pattern_str}: {count}', ha='left', va='top', 
                     fontsize=9, transform=ax2.transAxes)
            y_pos -= 0.06
        y_pos -= 0.02
    
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    # 3. 2-gram transition heatmap (second row, left)
    ax3 = fig.add_subplot(gs[1, :2])
    
    # Create 2-gram transition matrix
    n_clusters = len(np.unique(cluster_ids))
    transition_matrix = np.zeros((n_clusters, n_clusters))
    
    for pattern, count in ngram_stats[2]['counts'].items():
        i, j = pattern
        transition_matrix[i, j] = count
    
    # Normalize by row
    row_sums = transition_matrix.sum(axis=1, keepdims=True)
    transition_matrix = np.divide(transition_matrix, row_sums, 
                                  out=np.zeros_like(transition_matrix), 
                                  where=row_sums!=0)
    
    sns.heatmap(transition_matrix, annot=False, cmap='YlOrRd', 
                square=True, ax=ax3, cbar_kws={'label': 'Probability'})
    ax3.set_title('2-gram Transition Matrix', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Next Cluster')
    ax3.set_ylabel('Current Cluster')
    
    # 4. Pattern length distribution (second row, right)
    ax4 = fig.add_subplot(gs[1, 2:])
    
    n_values = [2, 3, 4, 5]
    unique_counts = [ngram_stats[n]['unique_count'] for n in n_values]
    total_counts = [ngram_stats[n]['total_count'] for n in n_values]
    
    x = np.arange(len(n_values))
    width = 0.35
    
    ax4.bar(x - width/2, unique_counts, width, label='Unique Patterns', 
            color='#FF6B6B', alpha=0.8)
    ax4.bar(x + width/2, total_counts, width, label='Total Patterns', 
            color='#4ECDC4', alpha=0.8)
    
    ax4.set_xlabel('N-gram Size')
    ax4.set_ylabel('Count')
    ax4.set_title('Pattern Count Comparison', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'{n}-gram' for n in n_values])
    ax4.legend()
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    # 5. Entropy trends (third row, left)
    ax5 = fig.add_subplot(gs[2, :2])
    
    entropies = [ngram_stats[n]['entropy'] for n in n_values]
    ax5.plot(n_values, entropies, 'o-', linewidth=3, markersize=8, 
             color='#45B7D1', markerfacecolor='white', markeredgewidth=2)
    ax5.set_xlabel('N-gram Size')
    ax5.set_ylabel('Entropy (bits)')
    ax5.set_title('Pattern Complexity (Entropy)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.set_xticks(n_values)
    
    # 6. Coverage analysis (third row, right)
    ax6 = fig.add_subplot(gs[2, 2:])
    
    coverages = [ngram_stats[n]['coverage'] for n in n_values]
    theoretical_maxes = [ngram_stats[n]['theoretical_max'] for n in n_values]
    unique_counts = [ngram_stats[n]['unique_count'] for n in n_values]
    
    x = np.arange(len(n_values))
    ax6.bar(x, coverages, color='#45B7D1', alpha=0.8, label='Actual Coverage')
    
    # Add theoretical maximum line
    ax6_twin = ax6.twinx()
    ax6_twin.plot(x, theoretical_maxes, 'ro-', linewidth=2, markersize=6, 
                  label='Theoretical Max')
    ax6_twin.set_ylabel('Theoretical Maximum', color='r')
    ax6_twin.tick_params(axis='y', labelcolor='r')
    ax6_twin.set_yscale('log')
    
    ax6.set_xlabel('N-gram Size')
    ax6.set_ylabel('Coverage Ratio')
    ax6.set_title('Pattern Space Coverage', fontsize=12, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels([f'{n}-gram' for n in n_values])
    ax6.grid(True, alpha=0.3)
    
    # 7. Summary statistics table (bottom row)
    ax7 = fig.add_subplot(gs[3, :])
    
    # Create summary table
    table_data = []
    for n in n_values:
        stats = ngram_stats[n]
        table_data.append([
            f'{n}-gram',
            f"{stats['total_count']:,}",
            f"{stats['unique_count']:,}",
            f"{stats['entropy']:.2f}",
            f"{stats['repetition_rate']:.3f}",
            f"{stats['coverage']:.4f}"
        ])
    
    columns = ['N-gram', 'Total\nPatterns', 'Unique\nPatterns', 'Entropy\n(bits)', 
               'Repetition\nRate', 'Coverage\nRatio']
    
    table = ax7.table(cellText=table_data, colLabels=columns, 
                      cellLoc='center', loc='center',
                      cellColours=[['#f0f0f0']*6 for _ in table_data])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the table
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#4ECDC4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax7.axis('off')
    ax7.set_title('N-gram Analysis Summary Statistics', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save the plot
    save_path = save_dir / "ngram_comprehensive_analysis.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Comprehensive visualization saved to {save_path}")
    
    return fig

def create_network_visualization(ngram_stats, save_dir, top_k=20):
    """
    Create network visualization of most frequent n-gram patterns
    """
    print("Creating network visualization...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, n in enumerate([2, 3, 4]):
        ax = axes[idx]
        
        # Get top patterns
        top_patterns = ngram_stats[n]['most_common'][:top_k]
        
        if n == 2:
            # For 2-grams, create a directed graph
            G = nx.DiGraph()
            
            for pattern, count in top_patterns:
                i, j = pattern
                G.add_edge(i, j, weight=count)
            
            # Position nodes in a circle
            pos = nx.circular_layout(G)
            
            # Draw edges with thickness proportional to weight
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            max_weight = max(weights) if weights else 1
            
            nx.draw_networkx_edges(G, pos, edge_color='gray', 
                                   width=[3 * w / max_weight for w in weights],
                                   alpha=0.6, ax=ax, arrows=True, arrowsize=20)
            
            # Draw nodes
            nx.draw_networkx_nodes(G, pos, node_color='#FF6B6B', 
                                   node_size=500, alpha=0.8, ax=ax)
            
            # Draw labels
            nx.draw_networkx_labels(G, pos, font_size=8, font_color='white', 
                                    font_weight='bold', ax=ax)
            
        else:
            # For 3-grams and 4-grams, create a hierarchical layout
            patterns_text = []
            frequencies = []
            
            for pattern, count in top_patterns:
                pattern_str = ' → '.join(map(str, pattern))
                patterns_text.append(pattern_str)
                frequencies.append(count)
            
            # Create horizontal bar chart
            y_pos = np.arange(len(patterns_text))
            colors = plt.cm.viridis([f/max(frequencies) for f in frequencies])
            
            bars = ax.barh(y_pos, frequencies, color=colors, alpha=0.8)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(patterns_text, fontsize=8)
            ax.set_xlabel('Frequency')
            
            # Add frequency labels on bars
            for i, (bar, freq) in enumerate(zip(bars, frequencies)):
                ax.text(bar.get_width() + max(frequencies)*0.01, bar.get_y() + bar.get_height()/2,
                        str(freq), ha='left', va='center', fontsize=8)
        
        ax.set_title(f'Top {top_k} {n}-gram Patterns', fontsize=12, fontweight='bold')
        ax.axis('off' if n == 2 else 'on')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = save_dir / "ngram_network_analysis.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Network visualization saved to {save_path}")
    
    return fig

def main():
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Define paths using relative paths from script location
    script_dir = Path(__file__).parent
    project_root = script_dir.parent  # Go up one level from grammar/ to project root
    data_dir = project_root / "patched_datasets_256"
    kmeans_model_path = project_root / "kmeans_models_32" / "kmeans_k32.pkl"
    
    # Create ngram_analysis directory for PNG outputs
    png_output_dir = script_dir / "ngram_analysis"
    png_output_dir.mkdir(exist_ok=True)
    
    # Keep pickle files in the script directory for backwards compatibility
    output_dir = script_dir
    
    print("=== Step 1: Loading and sampling datasets ===")
    combined_data = load_datasets_and_sample(data_dir, n_samples=30000)
    
    print("\n=== Step 2: Sliding window sampling ===")
    windowed_data = sliding_window_sampling(combined_data, window_size=32, step_size=32)
    
    print("\n=== Step 3: Mapping to cluster IDs ===")
    cluster_ids = map_to_cluster_ids(windowed_data, kmeans_model_path)
    
    print("\n=== Step 4: Calculating n-gram statistics ===")
    ngram_stats = calculate_ngram_statistics(cluster_ids, max_n=5)
    
    print("\n=== Step 5: Creating comprehensive visualization ===")
    fig1 = create_comprehensive_visualization(ngram_stats, cluster_ids, png_output_dir)
    
    print("\n=== Step 6: Creating network visualization ===")
    fig2 = create_network_visualization(ngram_stats, png_output_dir, top_k=15)
    
    # Save the analysis results
    results = {
        'ngram_stats': ngram_stats,
        'cluster_ids': cluster_ids,
        'n_samples': len(cluster_ids)
    }
    
    results_path = output_dir / "ngram_analysis_results.pkl"
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {results_path}")
    
    # Print comprehensive summary
    print("\n=== N-gram Analysis Summary ===")
    print(f"Total sequences analyzed: {len(cluster_ids)}")
    print(f"Number of unique clusters: {len(np.unique(cluster_ids))}")
    
    for n in [2, 3, 4, 5]:
        stats = ngram_stats[n]
        print(f"\n{n}-gram Analysis:")
        print(f"  Total patterns: {stats['total_count']:,}")
        print(f"  Unique patterns: {stats['unique_count']:,}")
        print(f"  Entropy: {stats['entropy']:.3f} bits")
        print(f"  Repetition rate: {stats['repetition_rate']:.3f}")
        print(f"  Coverage: {stats['coverage']:.6f}")
        print(f"  Most frequent pattern: {stats['most_common'][0][0]} (count: {stats['most_common'][0][1]})")

if __name__ == "__main__":
    main()