# Time Series Similar Patches Analysis - automatic discovery
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

rng = np.random.default_rng(42)

# --- 1) Generate random time series ---
n = 3000
segment_length = 100  # Each segment is 100 points
x = np.arange(n)

# Generate a complex random time series
base_trend = (np.sin(x * 0.005) * 15 + 
              np.cos(x * 0.008) * 10 + 
              np.sin(x * 0.02) * 5)
random_walk = np.cumsum(rng.normal(0, 0.3, n))
noise = rng.normal(0, 2, n)
signal = base_trend + random_walk + noise

print(f"Generated random time series with {n} points")

# --- 2) Find segments with similar trends ---
def calculate_trend_similarity(seg1, seg2):
    """Calculate trend similarity using multiple metrics"""
    # Normalize segments to same scale
    norm_seg1 = (seg1 - seg1.mean()) / (seg1.std() + 1e-9)
    norm_seg2 = (seg2 - seg2.mean()) / (seg2.std() + 1e-9)
    
    # 1. Correlation of first derivatives (trend similarity)
    grad1 = np.gradient(norm_seg1)
    grad2 = np.gradient(norm_seg2)
    trend_corr = np.corrcoef(grad1, grad2)[0, 1] if not np.isnan(np.corrcoef(grad1, grad2)[0, 1]) else 0
    
    # 2. Shape correlation
    shape_corr = np.corrcoef(norm_seg1, norm_seg2)[0, 1] if not np.isnan(np.corrcoef(norm_seg1, norm_seg2)[0, 1]) else 0
    
    # Combine similarities
    return 0.6 * trend_corr + 0.4 * shape_corr

# Extract all possible non-overlapping segments
segments = []
segment_starts = []
step_size = 20  # Step size for sliding window

for i in range(0, n - segment_length + 1, step_size):
    segment = signal[i:i + segment_length]
    segments.append(segment)
    segment_starts.append(i)

print(f"Extracted {len(segments)} candidate segments")

# Find the three most similar segments (ensuring no overlap)
best_similarity = -1
best_indices = None

print("Searching for three most similar trend segments...")
for i in range(len(segments)):
    for j in range(i + 1, len(segments)):
        for k in range(j + 1, len(segments)):
            # Check for overlap
            start_i, start_j, start_k = segment_starts[i], segment_starts[j], segment_starts[k]
            
            # Ensure no overlap (segments must be at least segment_length apart)
            if (abs(start_i - start_j) >= segment_length and 
                abs(start_i - start_k) >= segment_length and 
                abs(start_j - start_k) >= segment_length):
                
                # Calculate pairwise similarities
                sim_ij = calculate_trend_similarity(segments[i], segments[j])
                sim_ik = calculate_trend_similarity(segments[i], segments[k])
                sim_jk = calculate_trend_similarity(segments[j], segments[k])
                
                # Average similarity
                avg_similarity = (sim_ij + sim_ik + sim_jk) / 3
                
                if avg_similarity > best_similarity:
                    best_similarity = avg_similarity
                    best_indices = (i, j, k)

# Get the best three segments
if best_indices:
    selected_starts = [segment_starts[i] for i in best_indices]
    selected_segments = [segments[i] for i in best_indices]
    print(f"Found similar segments at positions: {selected_starts}")
    print(f"Average similarity score: {best_similarity:.3f}")
else:
    print("No suitable similar segments found")
    selected_starts = [500, 1500, 2500]  # Fallback
    selected_segments = [signal[s:s+segment_length] for s in selected_starts]

# --- 3) Combined figure with four subplots (1x4 horizontal) ---
def zscore(y):
    """Z-score normalization"""
    y = np.asarray(y)
    return (y - y.mean()) / (y.std(ddof=0) + 1e-9)

fig = plt.figure(figsize=(20, 5))

# First subplot: Complete time series with highlighted patches
ax1 = plt.subplot(1, 4, 1)
ax1.plot(x, signal, linewidth=1.2, alpha=0.6, color='gray', label="Complete Signal")

colors = ['#C62828', '#00838F', '#1565C0']
labels = ["Patch A", "Patch B", "Patch C"]
for (start, lbl, color) in zip(selected_starts, labels, colors):
    segment_x = np.arange(start, start + segment_length)
    segment_y = signal[start:start + segment_length]
    ax1.plot(segment_x, segment_y, linewidth=3, color=color, label=f"{lbl}")
    ax1.scatter([start], [signal[start]], s=50, color=color, zorder=3)

ax1.set_title("Similar Patches")
ax1.set_xlabel("Time Index")
ax1.set_ylabel("Signal Amplitude")
ax1.legend()
ax1.grid(alpha=0.25)
# Add subplot label (A)
ax1.text(0.5, -0.15, '(A)', transform=ax1.transAxes, ha='center', va='top', fontsize=14, fontweight='bold')

# Second subplot: Z-score normalized similar patches
ax2 = plt.subplot(1, 4, 2)
offsets = [3.0, 1.0, -1.5]
for i, (patch, offset, lbl, start, color) in enumerate(zip(selected_segments, offsets, labels, selected_starts, colors)):
    z_patch = zscore(patch)
    ax2.plot(np.arange(segment_length), z_patch + offset, linewidth=2.5, color=color, 
             label=f"{lbl} (Start: {start})")
    ax2.axhline(offset, linestyle="dotted", linewidth=1.2, color=color, alpha=0.7)

ax2.set_title("Aligned Similar Patches")
ax2.set_xlabel("Time Steps (of patch)")
ax2.set_ylabel("Z-score")
ax2.legend(loc='lower left')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.text(0.5, -0.15, '(B)', transform=ax2.transAxes, ha='center', va='top', fontsize=14, fontweight='bold')

# Panel 3: Time Series Model Embedding (Pattern A/B overlapping clusters) - now (C)
ax3 = plt.subplot(1, 4, 3, projection='3d')

# Generate Pattern A cluster (farther apart)
pattern_a_center = [2, 3, 4]
pattern_a_points = rng.normal(pattern_a_center, 1.0, (25, 3))

# Generate Pattern B cluster with more separation
pattern_b_center = [8, 9, 10]  # Much farther for clear separation
pattern_b_points = rng.normal(pattern_b_center, 1.0, (25, 3))

# Plot most Pattern A points in orange
ax3.scatter(pattern_a_points[3:, 0], pattern_a_points[3:, 1], pattern_a_points[3:, 2],
           color='#FF6F00', s=50, alpha=0.6, label='Pattern A')  # Orange

# Plot three specific Pattern A points with B graph colors (to show patch correspondence)
patch_colors = ['#C62828', '#00838F', '#1565C0']  # Same as B graph patches
patch_labels = ['Patch A', 'Patch B', 'Patch C']
for i in range(3):
    ax3.scatter(pattern_a_points[i, 0], pattern_a_points[i, 1], pattern_a_points[i, 2],
               color=patch_colors[i], s=80, alpha=0.9,
               edgecolor='white', linewidth=1)  # Remove individual labels

# Plot Pattern B points in purple
ax3.scatter(pattern_b_points[:, 0], pattern_b_points[:, 1], pattern_b_points[:, 2],
           color='#8E24AA', s=50, alpha=0.6, label='Pattern B')  # Purple

# Add semi-transparent spheres to represent cluster ranges
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches

# Draw spheres (simplified as wireframes for visibility)
u = np.linspace(0, 2 * np.pi, 20)
v = np.linspace(0, np.pi, 20)
x_sphere = np.outer(np.cos(u), np.sin(v))
y_sphere = np.outer(np.sin(u), np.sin(v))
z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))

# Pattern A sphere
ax3.plot_wireframe(pattern_a_center[0] + 1.5*x_sphere,
                   pattern_a_center[1] + 1.5*y_sphere,
                   pattern_a_center[2] + 1.5*z_sphere,
                   alpha=0.1, color='#FF6F00')  # Orange

# Pattern B sphere
ax3.plot_wireframe(pattern_b_center[0] + 1.5*x_sphere,
                   pattern_b_center[1] + 1.5*y_sphere,
                   pattern_b_center[2] + 1.5*z_sphere,
                   alpha=0.1, color='#8E24AA')  # Purple

ax3.set_title("Time Series Model: Overlapping Pattern Clusters")
ax3.set_xlabel("Dimension 1")
ax3.set_ylabel("Dimension 2")
ax3.set_zlabel("Dimension 3")
# Custom legend with only Pattern A and Pattern B
import matplotlib.patches as mpatches
pattern_a_patch = mpatches.Patch(color='#FF6F00', label='Pattern A')
pattern_b_patch = mpatches.Patch(color='#8E24AA', label='Pattern B')
ax3.legend(handles=[pattern_a_patch, pattern_b_patch])
# Add subplot label (C)
ax3.text2D(0.5, -0.15, '(C)', transform=ax3.transAxes, ha='center', va='top', fontsize=14, fontweight='bold')

# Fourth subplot: Language Model - Distant Word Embeddings - now (D)
ax4 = plt.subplot(1, 4, 4, projection='3d')
# Two words with large semantic distance in embedding space
word_a = [1, 2, 1]
word_b = [8, 7, 9]

ax4.scatter(*word_a, color='#FF6F00', s=150, alpha=0.8, label='Word A')  # Orange (same as Pattern A)
ax4.scatter(*word_b, color='#8E24AA', s=150, alpha=0.8, label='Word B')  # Purple (same as Pattern B)

ax4.set_title("Language Model: Distant Word Embeddings")
ax4.set_xlabel("Dimension 1")
ax4.set_ylabel("Dimension 2")
ax4.set_zlabel("Dimension 3")
ax4.legend()
# Add subplot label (D)
ax4.text2D(0.5, -0.15, '(D)', transform=ax4.transAxes, ha='center', va='top', fontsize=14, fontweight='bold')

combined_path = Path("introduction/time_series_similar_patches_combined.pdf")
combined_path.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(combined_path, bbox_inches="tight")
plt.show()

print(f"\nGenerated combined figure with four panels:")
print(f"Panel 1 (Left): Similar Patches")
print(f"Panel 2 (Center-Left): Aligned Similar Patches")
print(f"Panel 3 (Center-Right): Time Series Model - Overlapping Pattern Clusters")
print(f"Panel 4 (Right): Language Model - Distant Word Embeddings")
print(f"Saved to: {combined_path}")

# Caption
caption = """
Caption: Comparison of temporal pattern discovery and embedding representations.
(A) Identification of similar time series segments: Three highlighted patches (Patch A/B/C)
demonstrate identical trend shapes despite varying amplitudes across different time periods.
(B) Pattern alignment through normalization: After Z-score normalization and temporal alignment,
the curves converge, revealing their shared latent temporal motif structure.
(C-D) Embedding space comparison: Time series patches form probability clouds where patches of the
same motif cluster into separable yet internally continuous regions, while language model tokens appear as discrete singleton points
in embedding space, illustrating the concept
of "distributional tokens" in temporal pattern analysis.
"""

print(caption)
print(f"\nEmbedding Vectors Visualization complete!")