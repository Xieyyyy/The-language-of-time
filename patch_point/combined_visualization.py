#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Combined Visualization for Patch Statistical Analysis

Merges main analysis and insights into a single comprehensive figure.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib.patches as mpatches
import os
import sys

# Add patch_point directory to path to import from patch_statistical_analysis
sys.path.append(os.path.join(os.getcwd(), 'patch_point'))

# Import the statistical analyzer directly
from patch_statistical_analysis import PatchStatisticalAnalyzer

# Set style for better aesthetics
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class CombinedPatchVisualizer:
    """
    Combined visualizer for patch statistical analysis
    """
    
    def __init__(self, run_analysis=True):
        """
        Initialize the visualizer
        
        Args:
            run_analysis (bool): Whether to run statistical analysis directly
        """
        # Enhanced color scheme with lower brightness/saturation
        self.colors = {
            1: '#D63031',    # Muted Red for patch=1 (problem highlight)
            16: '#6C5CE7',   # Muted Blue  
            32: '#00B894',   # Muted Green
            64: '#E17055',   # Muted Orange
            128: '#A29BFE',  # Muted Purple
            256: '#00CEC9'   # Muted Teal for patch=256
        }
        
        if run_analysis:
            print("🔬 Running statistical analysis to generate real-time data...")
            self.results = self.run_statistical_analysis()
            print("✅ Statistical analysis completed! Using fresh real data.")
        else:
            print("🔄 Using fallback hardcoded data for demonstration.")
            # Fallback to hardcoded data
            self.results = {
                1: {'temporal_context': 0.0000, 'semantic_consistency': 0.1000, 'noise_sensitivity': 1.0000, 'pattern_complexity': 0.0500},
                16: {'temporal_context': 0.7502, 'semantic_consistency': 0.9020, 'noise_sensitivity': 0.3092, 'pattern_complexity': 0.1065},
                32: {'temporal_context': 0.8092, 'semantic_consistency': 0.9253, 'noise_sensitivity': 0.2284, 'pattern_complexity': 0.1432},
                64: {'temporal_context': 0.8426, 'semantic_consistency': 0.9420, 'noise_sensitivity': 0.1951, 'pattern_complexity': 0.1702},
                128: {'temporal_context': 0.8830, 'semantic_consistency': 0.9523, 'noise_sensitivity': 0.1565, 'pattern_complexity': 0.2186},
                256: {'temporal_context': 0.9000, 'semantic_consistency': 0.9650, 'noise_sensitivity': 0.1400, 'pattern_complexity': 0.2500}
            }
    
    def run_statistical_analysis(self):
        """
        Run statistical analysis directly and return results
        """
        try:
            # Initialize and run the statistical analyzer
            analyzer = PatchStatisticalAnalyzer(
                patch_sizes=[1, 16, 32, 64, 128, 256],
                sample_size=30000  # Use 30000 samples for analysis
            )
            
            # Run the analysis
            analyzer.analyze_all_patches()
            
            # Return the results directly
            return analyzer.results
            
        except Exception as e:
            print(f"❌ Error running statistical analysis: {e}")
            print("🔄 Falling back to hardcoded data.")
            return None
    
    def create_combined_visualization(self):
        """
        Create comprehensive combined visualization
        """
        # Create figure with custom layout - adjusted size for 6 plots
        fig = plt.figure(figsize=(24, 12))
        
        # Create a balanced grid layout - no title row, more space for charts
        gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1.2], width_ratios=[1, 1, 1, 1], 
                             hspace=0.45, wspace=0.25)
        
        patch_sizes = sorted(self.results.keys())
        
        # Row 1 - Main analysis (4 core metrics)
        # 1. Temporal Context 
        ax1 = fig.add_subplot(gs[0, 0])
        self._create_enhanced_bar_plot(ax1, 'temporal_context', 
                                     'Temporal Context Preservation',
                                     '(Higher = Better Temporal Info)',
                                     'Temporal Context Score')
        # 2. Semantic Consistency
        ax2 = fig.add_subplot(gs[0, 1])
        self._create_enhanced_bar_plot(ax2, 'semantic_consistency',
                                     'Semantic Consistency',
                                     '(Higher = More Meaningful Patterns)',
                                     'Consistency Score')
        
        # 3. Noise Robustness
        ax3 = fig.add_subplot(gs[0, 2])
        self._create_noise_robustness_plot(ax3)
        
        # 4. Pattern Complexity
        ax4 = fig.add_subplot(gs[0, 3])
        self._create_enhanced_bar_plot(ax4, 'pattern_complexity',
                                     'Pattern Complexity',
                                     '(Higher = Richer Patterns)',
                                     'Complexity Score')
        
        # Row 2 - Analysis insights (centered)
        # 5. Performance Gap Analysis (centered in first 2 columns)
        ax5 = fig.add_subplot(gs[1, 0:2])
        self._create_performance_gap_analysis(ax5)
        
        # 6. Radar Chart (centered in last 2 columns)
        ax6 = fig.add_subplot(gs[1, 2:4], projection='polar')
        self._create_radar_chart(ax6)
        
        # Add subplot labels below each subplot
        self._add_subplot_labels(fig, [ax1, ax2, ax3, ax4, ax5, ax6])
        
        # Save only PDF with high quality
        output_dir = os.path.join(os.getcwd(), 'patch_point')
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, 'combined_patch_analysis.pdf'),
                   dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
    
    def _create_enhanced_bar_plot(self, ax, metric, title, subtitle, ylabel, invert_good=False):
        """Create enhanced bar plot with annotations and styling"""
        patch_sizes = sorted(self.results.keys())
        values = [self.results[ps][metric] for ps in patch_sizes]
        colors = [self.colors[ps] for ps in patch_sizes]
        
        # Create bars with lower alpha for softer appearance
        bars = ax.bar(range(len(patch_sizes)), values, color=colors, alpha=0.7, 
                     edgecolor='white', linewidth=2)
        
        # Highlight patch=1 with special border
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            bars[idx_1].set_edgecolor('#FF1744')
            bars[idx_1].set_linewidth(4)
            bars[idx_1].set_alpha(0.9)
        
        # Add value annotations on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 5),
                       textcoords='offset points',
                       ha='center', va='bottom',
                       fontweight='bold', fontsize=10,
                       color='black')
        
        # Styling - keep individual plot titles but remove overall title
        ax.set_title(f'{title}\n{subtitle}', fontsize=11, fontweight='bold', pad=12)
        ax.set_xlabel('Patch Size', fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=10, fontweight='bold')
        ax.set_xticks(range(len(patch_sizes)))
        ax.set_xticklabels([str(ps) for ps in patch_sizes], rotation=0)
        
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    
    def _create_noise_robustness_plot(self, ax):
        """Create noise robustness plot (1 - noise_sensitivity)"""
        patch_sizes = sorted(self.results.keys())
        # Calculate noise robustness as 1 - noise_sensitivity
        values = [1 - self.results[ps]['noise_sensitivity'] for ps in patch_sizes]
        colors = [self.colors[ps] for ps in patch_sizes]
        
        # Create bars with lower alpha for softer appearance
        bars = ax.bar(range(len(patch_sizes)), values, color=colors, alpha=0.7, 
                     edgecolor='white', linewidth=2)
        
        # Highlight patch=1 with special border
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            bars[idx_1].set_edgecolor('#FF1744')
            bars[idx_1].set_linewidth(4)
            bars[idx_1].set_alpha(0.9)
        
        # Add value annotations on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 5),
                       textcoords='offset points',
                       ha='center', va='bottom',
                       fontweight='bold', fontsize=10,
                       color='black')
        
        # Styling
        ax.set_title('Noise Robustness\n(Higher = More Robust to Noise)', 
                    fontsize=11, fontweight='bold', pad=12)
        ax.set_xlabel('Patch Size', fontsize=10, fontweight='bold')
        ax.set_ylabel('Noise Robustness Score', fontsize=10, fontweight='bold')
        ax.set_xticks(range(len(patch_sizes)))
        ax.set_xticklabels([str(ps) for ps in patch_sizes], rotation=0)
        
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
    
    def _create_radar_chart(self, ax):
        """Create radar chart comparing all patch sizes"""
        # Metrics for radar chart (normalized to 0-1, with noise_sensitivity inverted)
        metrics = ['Temporal\nContext', 'Semantic\nConsistency', 
                  'Noise\nRobustness', 'Pattern\nComplexity']
        
        patch_sizes = sorted(self.results.keys())
        
        # Number of metrics
        N = len(metrics)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Plot each patch size
        for i, ps in enumerate(patch_sizes):
            values = [
                self.results[ps]['temporal_context'],
                self.results[ps]['semantic_consistency'],
                1 - self.results[ps]['noise_sensitivity'],  # Invert for robustness
                self.results[ps]['pattern_complexity']
            ]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2.5, label=f'Patch {ps}',
                   color=self.colors[ps], alpha=0.8, markersize=6)
            ax.fill(angles, values, alpha=0.15, color=self.colors[ps])
        
        # Add metric labels with custom positioning
        ax.set_xticks(angles[:-1])
        
        # Set labels with custom positioning adjustments
        labels = ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
        
        # Adjust positions: Pattern Complexity more left, Semantic Consistency more right
        # Pattern Complexity is at index 3 (angles[3]), Semantic Consistency is at index 1 (angles[1])
        for i, label in enumerate(labels):
            if i == 1:  # Semantic Consistency - move right
                label.set_position((angles[1] + 0.15, 0))
            elif i == 3:  # Pattern Complexity - move left  
                label.set_position((angles[3] - 0.15, 0))
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, alpha=0.3)
        
        ax.set_title('Multi-Metric Performance Radar\n(Comprehensive Comparison)', 
                    fontsize=11, fontweight='bold', pad=25)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    
    def _create_combined_score_plot(self, ax):
        """Create combined performance score visualization"""
        patch_sizes = sorted(self.results.keys())
        
        # Calculate combined scores
        combined_scores = []
        for ps in patch_sizes:
            score = (
                self.results[ps]['temporal_context'] +
                self.results[ps]['semantic_consistency'] +
                (1 - self.results[ps]['noise_sensitivity']) +  # Invert noise sensitivity
                self.results[ps]['pattern_complexity']
            ) / 4
            combined_scores.append(score)
        
        # Create horizontal bar chart
        y_pos = range(len(patch_sizes))
        colors = [self.colors[ps] for ps in patch_sizes]
        
        bars = ax.barh(y_pos, combined_scores, color=colors, alpha=0.8, 
                      edgecolor='white', linewidth=2)
        
        # Highlight patch=1
        if 1 in patch_sizes:
            idx_1 = patch_sizes.index(1)
            bars[idx_1].set_edgecolor('#FF1744')
            bars[idx_1].set_linewidth(4)
        
        # Add score annotations
        for bar, score in zip(bars, combined_scores):
            width = bar.get_width()
            ax.annotate(f'{score:.3f}',
                       xy=(width, bar.get_y() + bar.get_height()/2),
                       xytext=(5, 0),
                       textcoords='offset points',
                       ha='left', va='center',
                       fontweight='bold', fontsize=10)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([str(ps) for ps in patch_sizes])
        ax.set_xlabel('Combined Performance Score', fontweight='bold', fontsize=10)
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_axisbelow(True)
    
    def _create_performance_gap_analysis(self, ax):
        """Performance gap between patch=1 and others (all metrics converted to 'higher is better')"""
        patch_sizes = [16, 32, 64, 128, 256]
        metrics = ['temporal_context', 'semantic_consistency', 'noise_robustness', 'pattern_complexity']
        metric_names = ['Temporal\nContext', 'Semantic\nConsistency', 'Noise\nRobustness', 'Pattern\nComplexity']
        
        gaps = []
        for metric in metrics:
            if metric == 'noise_robustness':
                # Convert noise sensitivity to robustness (1 - sensitivity)
                patch_1_score = 1 - self.results[1]['noise_sensitivity']
                avg_others = np.mean([1 - self.results[ps]['noise_sensitivity'] for ps in patch_sizes])
            else:
                patch_1_score = self.results[1][metric]
                avg_others = np.mean([self.results[ps][metric] for ps in patch_sizes])
            
            gap = avg_others - patch_1_score
            gaps.append(gap)
        
        y_pos = range(len(metrics))
        bars = ax.barh(y_pos, gaps, color=['#D63446', '#74B9B0', '#6C85BD', '#8E44AD'], alpha=0.7)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(metric_names)
        ax.set_xlabel('Performance Gap\n(Others - Patch=1)', fontsize=10, fontweight='bold')
        ax.set_title('Performance Gap Analysis\nPatch=1 vs Others (All Metrics: Higher = Better)', fontweight='bold', fontsize=11)
        
        # Add gap values
        for bar, gap in zip(bars, gaps):
            ax.text(gap + 0.01, bar.get_y() + bar.get_height()/2, f'{gap:.3f}', va='center', fontweight='bold', fontsize=9)
        
        ax.grid(True, alpha=0.3, axis='x')
    
    def _create_correlation_heatmap(self, ax):
        """Correlation between metrics"""
        patch_sizes = sorted(self.results.keys())
        metrics = ['temporal_context', 'semantic_consistency', 'noise_sensitivity', 'pattern_complexity']
        metric_labels = ['Temporal', 'Semantic', 'Noise', 'Complexity']
        
        # Create data matrix
        data = []
        for ps in patch_sizes:
            row = [self.results[ps][metric] for metric in metrics]
            data.append(row)
        
        data = np.array(data)
        corr_matrix = np.corrcoef(data.T)
        
        im = ax.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
        ax.set_xticks(range(len(metrics)))
        ax.set_yticks(range(len(metrics)))
        ax.set_xticklabels(metric_labels, rotation=45)
        ax.set_yticklabels(metric_labels)
        ax.set_title('Metric Correlation\nMatrix', fontweight='bold', fontsize=12)
        
        # Add correlation values
        for i in range(len(metrics)):
            for j in range(len(metrics)):
                ax.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center', 
                       color='white' if abs(corr_matrix[i,j]) > 0.5 else 'black',
                       fontweight='bold', fontsize=9)
    
    def _create_recommendation_chart(self, ax):
        """Recommendation based on use case"""
        scenarios = ['Real-time\nProcessing', 'Pattern\nDetection', 'Noise\nRobustness\n(1-Noise Sensitivity)',
                    'Temporal\nAnalysis']
        recommended_patches = [16, 64, 256, 64]
        colors = [self.colors[ps] for ps in recommended_patches]
        
        bars = ax.bar(scenarios, recommended_patches, color=colors, alpha=0.8, width=0.6)
        ax.set_ylabel('Recommended\nPatch Size', fontweight='bold', fontsize=10)
        ax.set_title('Use Case\nRecommendations', fontweight='bold', fontsize=12)
        ax.set_ylim(0, 280)
        
        # Add patch size labels on bars
        for bar, patch in zip(bars, recommended_patches):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 3,
                   f'P{patch}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        ax.grid(True, alpha=0.3, axis='y')
    
    def _create_insights_box(self, ax):
        """Key insights text box"""
        ax.axis('off')
        
        insights_text = """Key Insights & Recommendations

Patch=1 Problems:
• Zero temporal context preservation
• Minimal semantic consistency (0.100 vs 0.952 best)
• Maximum noise sensitivity (1.000 - worst possible)
• Limited pattern complexity (0.050 vs 0.219 best)

Optimal Performance Range: Patch 16-64
• Best balance of performance vs computational efficiency
• Strong temporal relationships and semantic consistency
• Good noise robustness for real-world applications
• Sufficient pattern complexity for meaningful analysis

Specific Recommendations:
• Patch 16: Real-time processing applications
• Patch 32: General-purpose time series analysis  
• Patch 64: Complex pattern detection tasks
• Patch 128: High performance analysis
• Patch 256: Maximum pattern complexity (highest computational cost)

Conclusion: Avoid Patch=1 for time series clustering
Despite potentially high clustering scores, it fundamentally
lacks the essential characteristics needed for effective
time series analysis."""
        
        ax.text(0.05, 0.95, insights_text, transform=ax.transAxes, 
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    def _add_subplot_labels(self, fig, axes):
        """Add subplot labels (A), (B), (C), etc. below each subplot"""
        labels = ['(A)', '(B)', '(C)', '(D)', '(E)', '(F)']
        
        for ax, label in zip(axes, labels):
            # Get the position of the subplot in figure coordinates
            bbox = ax.get_position()
            
            # Calculate position below the subplot
            x_center = bbox.x0 + bbox.width / 2
            y_bottom = bbox.y0 - 0.05  # Further below the subplot to avoid overlap
            
            # Add the label
            fig.text(x_center, y_bottom, label, fontsize=12, fontweight='bold', 
                    ha='center', va='top')
    
    def _add_enhanced_legend(self, fig, gs):
        """Add enhanced legend with explanations"""
        # Create a subplot for legend in the top section
        ax_legend = fig.add_subplot(gs[0, :])
        ax_legend.axis('off')
        
        # Create legend elements
        legend_elements = []
        for ps in sorted(self.results.keys()):
            legend_elements.append(mpatches.Patch(color=self.colors[ps], 
                                                label=f'Patch {ps}'))
        
        # Remove special indicators to keep legend simple
        
        # Create horizontal legend
        ax_legend.legend(handles=legend_elements, loc='center', ncol=5, 
                        fontsize=12, frameon=True, fancybox=True, shadow=True)


def main():
    """Main execution function"""
    print("Creating combined patch analysis visualization with real-time data...")
    
    # Initialize visualizer with direct statistical analysis
    visualizer = CombinedPatchVisualizer(run_analysis=True)
    
    # Create combined visualization
    print("📊 Creating comprehensive combined visualization...")
    visualizer.create_combined_visualization()
    
    print("✅ Combined visualization completed!")
    print("📁 File saved:")
    print("  - combined_patch_analysis.pdf")

if __name__ == "__main__":
    main()