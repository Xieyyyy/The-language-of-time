import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import networkx as nx

def load_all_results():
    """
    Load both transition matrix and n-gram analysis results
    """
    # Use relative paths from current script location
    script_dir = Path(__file__).parent
    
    # Load n-gram results
    ngram_path = script_dir / "ngram_analysis_results.pkl"
    with open(ngram_path, 'rb') as f:
        ngram_results = pickle.load(f)
    
    # Load transition matrix results
    transition_path = script_dir / "transition_analysis_results.pkl"
    with open(transition_path, 'rb') as f:
        transition_results = pickle.load(f)
    
    return ngram_results['ngram_stats'], transition_results

def create_transition_graph(transition_matrix, ax, colors):
    """
    Create a networkx graph visualization of the transition matrix
    """
    # Create a directed graph
    G = nx.DiGraph()
    
    # Add nodes (assuming 32 clusters based on matrix shape)
    num_clusters = transition_matrix.shape[0]
    for i in range(num_clusters):
        G.add_node(i)
    
    # Add edges with weights for strong transitions (> threshold)
    threshold = 0.05  # Only show transitions with probability > 5%
    for i in range(num_clusters):
        for j in range(num_clusters):
            weight = transition_matrix[i, j]
            if weight > threshold:
                G.add_edge(i, j, weight=weight)
    
    # Set up the layout
    pos = nx.spring_layout(G, k=1.5, iterations=100)
    
    # Draw nodes with varying size based on sum of incident weights
    node_sizes = []
    for node in G.nodes():
        total_weight = sum([G[u][v]['weight'] for u, v in G.edges() if u == node or v == node])
        node_sizes.append(300 + total_weight * 1000)
    
    nx.draw_networkx_nodes(
        G, pos, node_size=node_sizes, node_color=colors['primary'], 
        alpha=0.85, ax=ax, edgecolors=colors['primary_dark'], linewidths=2.5
    )
    
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    edge_widths = [w * 18 for w in weights]
    normalized_weights = np.array(weights) / max(weights)
    edge_colors = []
    for w in normalized_weights:
        if w > 0.7:
            edge_colors.append(colors['accent2'])
        elif w > 0.4:
            edge_colors.append(colors['warning'])
        else:
            edge_colors.append(colors['neutral'])
    
    nx.draw_networkx_edges(
        G, pos, width=edge_widths, edge_color=edge_colors, 
        alpha=0.8, arrows=True, arrowstyle='->', arrowsize=25, ax=ax, 
        connectionstyle='arc3,rad=0.1'
    )
    nx.draw_networkx_labels(
        G, pos, font_size=10, font_weight='700', 
        font_family='sans-serif', font_color='white', ax=ax
    )
    
    ax.set_title(
        'Transition Network Graph\n(Strong transitions > 5%)', 
        fontsize=20, fontweight='700', pad=25, 
        fontfamily='sans-serif', color=colors['dark']
    )
    ax.axis('off')
    return G

def create_comprehensive_visualization(ngram_stats, transition_results, save_dir):
    """
    Create a comprehensive publication-quality visualization combining all analyses
    (Re-arranged into a compact 2x3 layout; (E) y-axes auto for each subplot)
    """
    print("Creating comprehensive publication-quality visualization...")
    
    # Style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig = plt.figure(figsize=(24, 10), facecolor='white')  # Wider aspect ratio
    
    # Pure white background
    fig.patch.set_facecolor('white')
    
    # Compact 2x3 grid with increased vertical spacing
    gs = GridSpec(
        2, 3, figure=fig,
        height_ratios=[1, 1],
        width_ratios=[1, 1, 1],
        hspace=0.45,  # Increased vertical spacing between top and bottom rows
        wspace=0.28, left=0.06, right=0.96, top=0.94, bottom=0.08
    )
    
    # Color scheme
    colors = {
        'primary': '#667eea', 'primary_dark': '#5a67d8',
        'secondary': '#764ba2', 'secondary_dark': '#667eea',
        'accent1': '#f093fb', 'accent2': '#f5576c',
        'success': '#48bb78', 'warning': '#ed8936',
        'neutral': '#718096', 'light': '#f7fafc', 'dark': '#2d3748'
    }
    
    # (A) Transition Matrix — top-left
    ax1 = fig.add_subplot(gs[0, 0])
    transition_matrix = transition_results['transition_matrix']
    from matplotlib.colors import LinearSegmentedColormap
    custom_colors = ['#f7fafc', '#e2e8f0', '#cbd5e0', colors['primary'], colors['primary_dark']]
    custom_cmap = LinearSegmentedColormap.from_list('modern', custom_colors, N=256)
    im = ax1.imshow(transition_matrix, cmap=custom_cmap, aspect='equal', interpolation='nearest')
    rect = patches.Rectangle((-0.5, -0.5), transition_matrix.shape[1], transition_matrix.shape[0], 
                             linewidth=2, edgecolor=colors['neutral'], facecolor='none', alpha=0.6)
    ax1.add_patch(rect)
    # Remove colorbar to align with D plot
    # cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, shrink=0.85)
    # cbar.set_label('Transition Probability', fontsize=14, fontweight='600', 
    #                fontfamily='sans-serif', color=colors['dark'])
    # cbar.ax.tick_params(labelsize=11, colors=colors['dark'])
    ax1.set_title('2-gram Transition Matrix\n(Cluster ID → Next Cluster ID)', 
                  fontsize=18, fontweight='700', pad=18, color=colors['dark'])
    ax1.set_xlabel('Next Cluster ID', fontsize=13, fontweight='600', color=colors['dark'], labelpad=6)
    ax1.set_ylabel('Current Cluster ID', fontsize=13, fontweight='600', color=colors['dark'], labelpad=6)
    ax1.tick_params(axis='both', which='major', labelsize=10, colors=colors['dark'])
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_color(colors['neutral']); ax1.spines['left'].set_color(colors['neutral'])
    ax1.text(0.5, -0.18, '(A)', transform=ax1.transAxes, fontsize=16, fontweight='bold', ha='center', va='top')
    
    # (B) Coverage Analysis — top-middle
    ax2 = fig.add_subplot(gs[0, 1])
    ax2_twin = ax2.twinx()
    n_values = [2, 3, 4, 5]
    coverages = [ngram_stats[n]['coverage'] for n in n_values]
    unique_counts = [ngram_stats[n]['unique_count'] for n in n_values]
    total_counts = [ngram_stats[n]['total_count'] for n in n_values]
    bar_width = 0.32
    x_pos = np.array(n_values)
    # Draw bar charts first (lower z-order)
    ax2_twin.bar(x_pos - bar_width/2, total_counts, bar_width, 
                 label='Total Patterns', color=colors['warning'], alpha=0.6,
                 edgecolor='white', linewidth=1.2, zorder=1)
    ax2_twin.bar(x_pos + bar_width/2, unique_counts, bar_width, 
                 label='Unique Patterns', color=colors['accent2'], alpha=0.6,
                 edgecolor='white', linewidth=1.2, zorder=1)
    # Draw line chart and annotations on top (higher z-order)
    ax2.plot(n_values, coverages, 'o-', color=colors['primary'], 
             linewidth=4, markersize=10, markerfacecolor='white', 
             markeredgewidth=3, markeredgecolor=colors['primary_dark'],
             label='Coverage Ratio', alpha=1.0, zorder=10)
    for n, coverage in zip(n_values, coverages):
        ax2.annotate(f'{coverage:.1%}', (n, coverage),
                     textcoords="offset points", xytext=(0, 10), ha='center',
                     fontsize=11, fontweight='700', color=colors['primary'],
                     bbox=dict(boxstyle='round,pad=0.25', facecolor='white', 
                               edgecolor=colors['primary'], alpha=0.9, linewidth=1.0),
                     zorder=15)
    ax2.set_ylabel('Coverage Ratio', fontsize=13, fontweight='600', color=colors['primary'], labelpad=6)
    ax2_twin.set_ylabel('Pattern Counts (log scale)', fontsize=13, fontweight='600', color=colors['dark'], labelpad=6)
    ax2_twin.set_yscale('log')
    ax2.set_title('N-gram Coverage Analysis\n(Pattern Space Exploration)', 
                  fontsize=18, fontweight='700', pad=16, color=colors['dark'])
    ax2.set_xticks(n_values); ax2.set_xticklabels([f'{n}-gram' for n in n_values], fontsize=12, color=colors['dark'])
    ax2.grid(True, alpha=0.25, linestyle='--', linewidth=0.8, color=colors['neutral'])
    ax2.tick_params(axis='y', labelsize=11, colors=colors['dark'])
    ax2_twin.tick_params(axis='y', labelsize=11, colors=colors['dark'])
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2_twin.spines['top'].set_visible(False); ax2_twin.spines['left'].set_visible(False)
    ax2.spines['bottom'].set_color(colors['neutral']); ax2.spines['left'].set_color(colors['neutral'])
    ax2_twin.spines['bottom'].set_color(colors['neutral']); ax2_twin.spines['right'].set_color(colors['neutral'])
    ax2.text(0.5, -0.2, '(B)', transform=ax2.transAxes, fontsize=16, fontweight='bold', ha='center', va='top')
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    legend = ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10,
                        frameon=True, fancybox=True, shadow=True)
    legend.get_frame().set_facecolor('white'); legend.get_frame().set_edgecolor(colors['neutral'])
    legend.get_frame().set_alpha(0.98); legend.get_frame().set_linewidth(1.2)
    
    # (C) N-gram Distribution Pie Chart — top-right
    ax3 = fig.add_subplot(gs[0, 2])
    ngram_labels = [f'{n}-gram' for n in n_values]
    unique_counts_pie = [ngram_stats[n]['unique_count'] for n in n_values]
    
    # Calculate percentages for labels
    total_count = sum(unique_counts_pie)
    percentages = [count/total_count*100 for count in unique_counts_pie]
    labels_with_pct = [f'{label} ({pct:.1f}%)' for label, pct in zip(ngram_labels, percentages)]
    
    # Create pie chart without autopct labels
    wedges, texts = ax3.pie(
        unique_counts_pie, labels=labels_with_pct, 
        colors=[colors['primary'], colors['secondary'], colors['accent1'], colors['warning']],
        startangle=90,
        textprops={'fontsize': 11, 'fontweight': '600', 'fontfamily': 'sans-serif', 'color': colors['dark']},
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    
    # Adjust positions of overlapping labels (2-gram and 3-gram)
    # Move 2-gram label up and 3-gram label down to avoid overlap
    for i, text in enumerate(texts):
        if i == 0:  # 2-gram label
            x, y = text.get_position()
            text.set_position((x, y + 0.1))  # Move up
        elif i == 1:  # 3-gram label
            x, y = text.get_position()
            text.set_position((x, y - 0.1))  # Move down
    
    ax3.set_title('N-gram Pattern Distribution\n(Unique Patterns)', 
                  fontsize=16, fontweight='700', pad=14, color=colors['dark'])
    total_unique = sum(unique_counts_pie)
    ax3.text(0.5, -1.15, f'Total Unique Patterns: {total_unique:,}', 
             transform=ax3.transAxes, ha='center', va='center',
             fontsize=11, fontweight='600', color=colors['dark'],
             bbox=dict(boxstyle='round,pad=0.35', facecolor=colors['light'], 
                       edgecolor=colors['neutral'], alpha=0.85))
    ax3.text(0.5, -0.2, '(C)', transform=ax3.transAxes, fontsize=16, fontweight='bold', ha='center', va='top')
    
    # (D) Pattern Complexity & Repetition — bottom-left
    ax4 = fig.add_subplot(gs[1, 0]); ax4_twin = ax4.twinx()
    entropies = [ngram_stats[n]['entropy'] for n in n_values]
    repetition_rates = [ngram_stats[n]['repetition_rate'] for n in n_values]
    ax4.plot(n_values, entropies, 'o-', color=colors['secondary'], 
             linewidth=4, markersize=10, markerfacecolor='white', 
             markeredgewidth=3, markeredgecolor=colors['secondary_dark'],
             label='Pattern Complexity (Entropy)', alpha=0.9, zorder=3)
    ax4_twin.plot(n_values, repetition_rates, 's-', color=colors['accent1'], 
                  linewidth=4, markersize=10, markerfacecolor='white', 
                  markeredgewidth=3, markeredgecolor=colors['accent2'],
                  label='Pattern Repetition Rate', alpha=0.9, zorder=3)
    ax4.plot(n_values, entropies, 'o-', color=colors['secondary'], linewidth=5, markersize=12, alpha=0.18, zorder=1)
    ax4_twin.plot(n_values, repetition_rates, 's-', color=colors['accent1'], linewidth=5, markersize=12, alpha=0.18, zorder=1)
    for n, entropy in zip(n_values, entropies):
        ax4.annotate(f'{entropy:.1f}', (n, entropy), 
                     textcoords="offset points", xytext=(0, 12), 
                     ha='center', fontsize=10, fontweight='700', color=colors['secondary'],
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                               edgecolor=colors['secondary'], alpha=0.9, linewidth=1.0))
    for n, rate in zip(n_values, repetition_rates):
        ax4_twin.annotate(f'{rate:.3f}', (n, rate), 
                          textcoords="offset points", xytext=(0, -18), 
                          ha='center', fontsize=10, fontweight='700', color=colors['accent1'],
                          bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                                    edgecolor=colors['accent1'], alpha=0.9, linewidth=1.0))
    ax4.set_ylabel('Entropy (bits)', fontsize=13, fontweight='600', color=colors['secondary'], labelpad=6)
    ax4_twin.set_ylabel('Repetition Rate', fontsize=13, fontweight='600', color=colors['accent1'], labelpad=6)
    ax4.set_title('Pattern Complexity & Repetition\n(Dual Y-Axis)', 
                  fontweight='700', fontsize=18, pad=16, color=colors['dark'])
    ax4.set_xticks(n_values); ax4.set_xticklabels([f'{n}-gram' for n in n_values], fontsize=12, color=colors['dark'])
    ax4.grid(True, alpha=0.25, linestyle='--', linewidth=0.8, color=colors['neutral'])
    ax4.tick_params(axis='both', which='major', labelsize=11, colors=colors['dark'])
    ax4_twin.tick_params(axis='y', labelsize=11, colors=colors['dark'])
    ax4.spines['top'].set_visible(False); ax4.spines['right'].set_visible(False)
    ax4_twin.spines['top'].set_visible(False); ax4_twin.spines['left'].set_visible(False)
    ax4.spines['bottom'].set_color(colors['neutral']); ax4.spines['left'].set_color(colors['neutral'])
    ax4_twin.spines['bottom'].set_color(colors['neutral']); ax4_twin.spines['right'].set_color(colors['neutral'])
    ax4.text(0.5, -0.2, '(D)', transform=ax4.transAxes, fontsize=16, fontweight='bold', ha='center', va='top')
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    legend = ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10,
                        frameon=True, fancybox=True, shadow=True)
    legend.get_frame().set_facecolor('white'); legend.get_frame().set_edgecolor(colors['neutral'])
    legend.get_frame().set_alpha(0.95); legend.get_frame().set_linewidth(1.2)
    
    # (E) Histogram — bottom-middle, showing all transitions only
    ax5 = fig.add_subplot(gs[1, 1])
    
    flat_transitions = transition_matrix.flatten()
    diagonal = np.diag(transition_matrix)
    off_diagonal = transition_matrix[~np.eye(transition_matrix.shape[0], dtype=bool)]
    bins = np.linspace(0, np.max(flat_transitions), 20)
    
    n_all, bins_all, patches_all = ax5.hist(
        flat_transitions, bins=bins, alpha=0.85, 
        color=colors['primary'], edgecolor='white', linewidth=1.2
    )
    ax5.set_title('All Transitions Distribution', fontsize=18, fontweight='700', color=colors['dark'], pad=16)
    ax5.set_ylabel('Count', fontsize=12, fontweight='600', color=colors['dark'])
    ax5.set_xlabel('Transition Probability', fontsize=12, fontweight='600', color=colors['dark'])
    ax5.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
    ax5.spines['top'].set_visible(False); ax5.spines['right'].set_visible(False)
    ax5.tick_params(axis='both', labelsize=10)
    ax5.set_ylim(bottom=0)  # 下限固定为0，上限自适应
    
    # Stats box for E plot
    mean_all = np.mean(flat_transitions)
    mean_diag = np.mean(diagonal)
    mean_off = np.mean(off_diagonal)
    max_prob = np.max(flat_transitions)
    strong_trans = np.sum(flat_transitions > 0.05)
    stats_text_e = (f"Statistics:\n"
                    f"Mean: {mean_all:.4f}\n"
                    f"Max: {max_prob:.4f}\n"
                    f"Strong (>0.05): {strong_trans}")
    ax5.text(
        0.98, 0.98, stats_text_e, transform=ax5.transAxes, 
        fontsize=10, color=colors['dark'], va='top', ha='right',
        bbox=dict(boxstyle='round,pad=0.35', facecolor=colors['light'], 
                  edgecolor=colors['neutral'], alpha=0.9, linewidth=1.0)
    )
    
    # (E) tag
    ax5.text(0.5, -0.22, '(E)', transform=ax5.transAxes, fontsize=16, fontweight='bold',
             ha='center', va='top')
    
    # (F) New informative plot - Transition Types Comparison - bottom-right
    ax6 = fig.add_subplot(gs[1, 2])
    
    # Calculate statistics for different transition types
    self_transitions = np.diag(transition_matrix)
    inter_transitions = transition_matrix[~np.eye(transition_matrix.shape[0], dtype=bool)]
    
    # Prepare data for box plot
    data = [self_transitions, inter_transitions]
    labels = ['Self-transitions', 'Inter-cluster']
    
    # Create box plot
    box_plot = ax6.boxplot(data, labels=labels, patch_artist=True,
                           boxprops=dict(facecolor=colors['accent1'], alpha=0.7),
                           medianprops=dict(color=colors['dark'], linewidth=2),
                           whiskerprops=dict(color=colors['neutral']),
                           capprops=dict(color=colors['neutral']),
                           flierprops=dict(marker='o', markerfacecolor=colors['warning'], 
                                         markersize=5, alpha=0.6))
    
    ax6.set_title('Transition Types Comparison', fontsize=18, fontweight='700', 
                  color=colors['dark'], pad=16)
    ax6.set_ylabel('Transition Probability', fontsize=12, fontweight='600', color=colors['dark'])
    ax6.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
    ax6.spines['top'].set_visible(False); ax6.spines['right'].set_visible(False)
    ax6.tick_params(axis='both', labelsize=10)
    ax6.set_ylim(bottom=0)
    
    # Add statistical annotations
    self_mean = np.mean(self_transitions)
    inter_mean = np.mean(inter_transitions)
    stats_text_f = (f"Means:\n"
                    f"Self: {self_mean:.4f}\n"
                    f"Inter: {inter_mean:.4f}")
    ax6.text(
        0.02, 0.98, stats_text_f, transform=ax6.transAxes, 
        fontsize=10, color=colors['dark'], va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.35', facecolor=colors['light'], 
                  edgecolor=colors['neutral'], alpha=0.9, linewidth=1.0)
    )
    
    # (F) tag
    ax6.text(0.5, -0.22, '(F)', transform=ax6.transAxes, fontsize=16, fontweight='bold',
             ha='center', va='top')
    
    # Overall formatting
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.subplots_adjust(top=0.94, bottom=0.07, left=0.06, right=0.96)
    return fig

def main():
    # Load all results
    print("Loading analysis results...")
    ngram_stats, transition_results = load_all_results()
    
    # Define output directory (same directory as script)
    output_dir = Path(__file__).parent
    
    # Create comprehensive visualization
    print("Creating comprehensive visualization...")
    fig = create_comprehensive_visualization(ngram_stats, transition_results, output_dir)
    
    # Save as both PNG and PDF with enhanced quality
    png_path = output_dir / "comprehensive_ngram_analysis_enhanced.png"
    pdf_path = output_dir / "comprehensive_ngram_analysis_enhanced.pdf"
    
    print(f"Saving high-quality PNG to {png_path}")
    fig.savefig(
        png_path, dpi=400, bbox_inches='tight', facecolor='white', 
        edgecolor='none', pad_inches=0.18
    )
    
    print(f"Saving high-quality PDF to {pdf_path}")
    fig.savefig(
        pdf_path, format='pdf', bbox_inches='tight', facecolor='white',
        edgecolor='none', pad_inches=0.18
    )
    
    print("Enhanced comprehensive visualization saved successfully!")
    print("Improvements include:")
    print("  • Increased spacing between top and bottom rows")
    print("  • E plot shows only all transitions histogram")
    print("  • Added new F plot comparing transition types (self vs inter-cluster)")
    print("  • Compact 2x3 layout (no spanning)")
    print("  • Legends placed in-plot")
    print("  • High-resolution output (400 DPI)")
    print("  • Sharpened heatmap (no interpolation blur)")
    
    # Close the figure to free memory
    plt.close(fig)
    return fig

if __name__ == "__main__":
    main()
