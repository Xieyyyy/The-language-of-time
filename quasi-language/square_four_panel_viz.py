import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def create_square_four_panel_visualization():
    # Load existing data
    input_file = os.path.join(os.getcwd(), "quasi-language", "combined_cluster_analysis_results.pkl")
    
    try:
        with open(input_file, 'rb') as f:
            results = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {input_file}")
        return
    
    output_path = os.path.join(os.getcwd(), "quasi-language")
    
    # Create figure with 2x2 layout - perfect square proportions
    fig = plt.figure(figsize=(16, 16))
    
    # Define color palette
    colors = ['#D98B8B', '#85C1E9', '#85C9A5', '#F4D03F', '#C8A9DB']
    k_values = results['k_values']
    
    # Create 2x2 grid layout with equal square proportions
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1], 
                         hspace=0.25, wspace=0.25, 
                         left=0.08, right=0.92, top=0.92, bottom=0.08)
    
    # ============================================================================
    # (A) TOP LEFT: Zipf Law Conformity Analysis
    # ============================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Plot Zipf curves
    for i, k in enumerate(k_values):
        cluster_counts = results['k_results'][k]['cluster_counts']
        sorted_counts = np.sort(cluster_counts)[::-1]
        ranks = np.arange(1, len(sorted_counts) + 1)
        
        ax1.loglog(ranks, sorted_counts, 'o-', color=colors[i], 
                  label=f'k={k}', markersize=4, linewidth=2, alpha=0.8)
    
    # Add reference line (ideal Zipf)
    first_counts = results['k_results'][k_values[0]]['cluster_counts']
    sorted_first = np.sort(first_counts)[::-1]
    ref_ranks = np.arange(1, len(sorted_first) + 1)
    ref_zipf = sorted_first[0] / ref_ranks
    ax1.loglog(ref_ranks, ref_zipf, '--k', label='Ideal Zipf (α=1)', linewidth=2)
    
    ax1.set_title('Zipf Law Analysis', fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Rank (log scale)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency (log scale)', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.text(0.02, 0.98, '(A)', transform=ax1.transAxes, 
             fontsize=18, fontweight='bold', va='top', ha='left')
    
    # ============================================================================
    # (B) TOP RIGHT: Frequency Distribution Heatmap
    # ============================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Create heatmap data
    all_counts = []
    for k in k_values:
        all_counts.extend(results['k_results'][k]['cluster_counts'])
    
    freq_bins = np.logspace(0, np.log10(max(all_counts)), 40)
    heatmap_data = np.zeros((len(k_values), len(freq_bins)-1))
    
    for i, k in enumerate(k_values):
        counts = results['k_results'][k]['cluster_counts']
        hist, _ = np.histogram(counts, bins=freq_bins)
        if np.sum(hist) > 0:
            heatmap_data[i, :] = hist / np.sum(hist)
    
    im = ax2.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', origin='lower')
    
    # Set labels
    ax2.set_yticks(range(len(k_values)))
    ax2.set_yticklabels([f'k={k}' for k in k_values])
    ax2.set_title('Frequency Distribution Heatmap', fontsize=16, fontweight='bold', pad=15)
    ax2.set_xlabel('Frequency Bins', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cluster Count (k)', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('Density', fontsize=11)
    
    ax2.text(0.02, 0.98, '(B)', transform=ax2.transAxes, 
             fontsize=18, fontweight='bold', va='top', ha='left')
    
    # ============================================================================
    # (C) BOTTOM LEFT: Box Plot Analysis
    # ============================================================================
    ax3 = fig.add_subplot(gs[1, 0])
    
    box_data = []
    for k in k_values:
        counts = results['k_results'][k]['cluster_counts']
        box_data.append(np.log10(counts + 1))
    
    # Create box plot
    bp = ax3.boxplot(box_data, labels=[f'k={k}' for k in k_values], 
                     patch_artist=True, showmeans=True)
    
    # Color the boxes
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(colors[i])
        patch.set_alpha(0.7)
    
    ax3.set_title('Distribution Analysis', fontsize=16, fontweight='bold', pad=15)
    ax3.set_xlabel('Cluster Count (k)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('log₁₀(Frequency + 1)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.text(0.02, 0.98, '(C)', transform=ax3.transAxes, 
             fontsize=18, fontweight='bold', va='top', ha='left')
    
    # ============================================================================
    # (D) BOTTOM RIGHT: Metrics Comparison
    # ============================================================================
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Calculate simple metrics
    metrics = {'Std Dev': [], 'Max/Min Ratio': [], 'CV': []}
    
    for k in k_values:
        counts = results['k_results'][k]['cluster_counts']
        
        std_dev = np.std(counts) / np.max(counts)  # normalized
        max_min_ratio = np.max(counts) / (np.min(counts) + 1e-6)
        max_min_ratio = np.log10(max_min_ratio) / 10  # normalized
        cv = np.std(counts) / (np.mean(counts) + 1e-6)
        cv = min(cv / 10, 1)  # normalized
        
        metrics['Std Dev'].append(std_dev)
        metrics['Max/Min Ratio'].append(max_min_ratio)
        metrics['CV'].append(cv)
    
    # Create grouped bar plot
    x = np.arange(len(k_values))
    width = 0.25
    
    ax4.bar(x - width, metrics['Std Dev'], width, label='Std Dev', 
           color=colors[0], alpha=0.7)
    ax4.bar(x, metrics['Max/Min Ratio'], width, label='Max/Min Ratio', 
           color=colors[1], alpha=0.7)
    ax4.bar(x + width, metrics['CV'], width, label='CV', 
           color=colors[2], alpha=0.7)
    
    ax4.set_title('Statistical Metrics', fontsize=16, fontweight='bold', pad=15)
    ax4.set_xlabel('Cluster Count (k)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Normalized Metric Values', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'k={k}' for k in k_values])
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.text(0.02, 0.98, '(D)', transform=ax4.transAxes, 
             fontsize=18, fontweight='bold', va='top', ha='left')
    
    # Save the figure
    output_file = os.path.join(output_path, "square_four_panel_visualization.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Square four-panel visualization saved to {output_file}")
    
    plt.show()

if __name__ == "__main__":
    create_square_four_panel_visualization()