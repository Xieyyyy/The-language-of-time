import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, ConnectionPatch
import matplotlib.colors as mcolors

# ========= 数据加载 =========
def load_ngram_and_transition():
    script_dir = Path(__file__).parent
    # 原始 n-gram 统计 + 转移矩阵
    ngram_path = script_dir / "ngram_analysis_results.pkl"
    transition_path = script_dir / "transition_analysis_results.pkl"
    with open(ngram_path, "rb") as f:
        ngram_results = pickle.load(f)
    with open(transition_path, "rb") as f:
        transition_results = pickle.load(f)
    return ngram_results["ngram_stats"], transition_results

def load_corrected_patterns():
    script_dir = Path(__file__).parent
    results_path = script_dir / "CORRECTED_ngram_analysis_results.pkl"
    with open(results_path, "rb") as f:
        results = pickle.load(f)
    # 结构：results["categorized_patterns"][n] -> {"self_loops": [(pattern, count), ...],
    #                                           "transitions": [(pattern, count), ...]}
    return results["categorized_patterns"]

# ========= 统一仪表盘 =========
def create_unified_grammar_dashboard(ngram_stats, transition_results, categorized_patterns, save_dir: Path,
                                     top_k_patterns: int = 10):
    """
    生成一张统一的出版级仪表盘，融合：
    - 转移矩阵
    - 覆盖率 + 模式计数
    - 熵 + 重复率
    - 自循环 vs 转移（2-gram Top-K）
    - 环形流向图（2-gram）
    - 摘要表
    - 关键洞察
    """
    # ===== 配色（统一、现代、对比明确） =====
    colors = {
        "primary":  "#2E86AB",  # 蓝（覆盖率线/主色）
        "accent1":  "#F18F01",  # 橙（总数）
        "accent2":  "#C73E1D",  # 红（唯一数）
        "secondary":"#A23B72",  # 紫（熵）
        "muted":    "#6C757D",  # 灰（重复率/文字）
        "loop":     "#FF6B9D",  # 粉（自循环）
        "trans":    "#4ECDC4",  # 青（转移）
        "cluster":  "#FFE66D",  # 黄（节点）
    }

    fig = plt.figure(figsize=(24, 16), facecolor="white")
    # 3x5 网格：进一步优化比例使内容更好地填充整个画布
    gs = GridSpec(
        3, 5, figure=fig,
        height_ratios=[1.1, 1.0, 1.1],  # 调整高度比例，使底部区域更大
        width_ratios=[1.0, 0.12, 1.3, 1.3, 1.3],  
        hspace=0.28, wspace=0.22  # 减小间距以充分利用空间
    )
    
    # 调整子图位置以更好地利用空间
    fig.subplots_adjust(top=0.93, bottom=0.05, left=0.05, right=0.97)

    # ========== A. 左上：转移矩阵 ==========
    axA = fig.add_subplot(gs[0, 0])
    T = transition_results["transition_matrix"]
    im = axA.imshow(T, cmap="YlOrRd", aspect="equal", interpolation="nearest")
    axA.set_title("2-gram Transition Matrix\n(Current Cluster → Next Cluster)", fontsize=14, fontweight="bold", pad=12)
    axA.set_xlabel("Next Cluster ID")
    axA.set_ylabel("Current Cluster ID")
    # 独立色条轴
    axA_cbar = fig.add_subplot(gs[0, 1])
    cbar = plt.colorbar(im, cax=axA_cbar)
    cbar.set_label("Transition Probability", fontsize=11, fontweight="bold")

    # ========== B. 右上：覆盖率 + 模式计数（对称柱 + 折线） ==========
    axB = fig.add_subplot(gs[0, 2:])
    axB2 = axB.twinx()
    n_values = [2, 3, 4, 5]
    coverages = [ngram_stats[n]["coverage"] for n in n_values]
    unique_counts = [ngram_stats[n]["unique_count"] for n in n_values]
    total_counts  = [ngram_stats[n]["total_count"] for n in n_values]

    # 折线：覆盖率
    axB.plot(n_values, coverages, "o-", linewidth=3.5, markersize=10,
             markerfacecolor="white", markeredgewidth=2.5, color=colors["primary"], label="Coverage Ratio", zorder=5)

    # 柱：计数（log）
    w = 0.35
    x = np.array(n_values)
    bars_total  = axB2.bar(x - w/2, total_counts, width=w, label="Total Patterns", color=colors["accent1"], alpha=0.85)
    bars_unique = axB2.bar(x + w/2, unique_counts, width=w, label="Unique Patterns", color=colors["accent2"], alpha=0.85)
    axB2.set_yscale("log")

    for i, n in enumerate(n_values):
        axB2.annotate(f"{coverages[i]:.1%}", (n, max(total_counts[i], unique_counts[i])),
                      textcoords="offset points", xytext=(0, 10), ha="center",
                      fontsize=10, fontweight="bold", color=colors["primary"])

    axB.set_xticks(n_values); axB.set_xticklabels([f"{n}-gram" for n in n_values])
    axB.set_ylabel("Coverage Ratio", fontweight="bold", color=colors["primary"])
    axB2.set_ylabel("Pattern Counts (log)", fontweight="bold")
    axB.grid(True, alpha=0.25)
    # 合并图例
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1+h2, l1+l2, loc="upper left", fontsize=10)

    # ========== C. 中左：熵 + 重复率（双轴同图） ==========
    axC = fig.add_subplot(gs[1, 0:2])
    entropies = [ngram_stats[n]["entropy"] for n in n_values]
    reps = [ngram_stats[n]["repetition_rate"] for n in n_values]

    ln1 = axC.plot(n_values, entropies, "o-", linewidth=3, markersize=9,
                   markerfacecolor="white", markeredgewidth=2, color=colors["secondary"], label="Entropy (bits)")
    for n, v in zip(n_values, entropies):
        axC.annotate(f"{v:.1f}", (n, v), textcoords="offset points", xytext=(0,10), ha="center", fontsize=9, fontweight="bold")
    axC.set_xlabel("N"); axC.set_xticks(n_values)
    axC.set_ylabel("Entropy (bits)", color=colors["secondary"], fontweight="bold")
    axC.grid(True, alpha=0.25)

    axC2 = axC.twinx()
    ln2 = axC2.plot(n_values, reps, "s--", linewidth=2.5, markersize=7,
                    markerfacecolor="white", markeredgewidth=2, color=colors["muted"], label="Repetition Rate")
    for n, v in zip(n_values, reps):
        axC2.annotate(f"{v:.3f}", (n, v), textcoords="offset points", xytext=(0,-14),
                      ha="center", fontsize=8, fontweight="bold", color=colors["muted"])
    axC2.set_ylabel("Repetition Rate", color=colors["muted"], fontweight="bold")

    # 联合图例
    labs = [l.get_label() for l in ln1+ln2]
    axC.legend(ln1+ln2, labs, loc="upper left", fontsize=10)

    # ========== D. 中右：2-gram 自循环 vs 转移 Top-K（水平条） ==========
    axD = fig.add_subplot(gs[1, 2:])
    cp2 = categorized_patterns.get(2, {"self_loops": [], "transitions": []})
    loop_pairs = cp2.get("self_loops", [])[:top_k_patterns]
    trans_pairs = cp2.get("transitions", [])[:top_k_patterns]

    labels, values, bar_colors = [], [], []
    types = []

    for pat, cnt in loop_pairs:
        labels.append(" → ".join(map(str, pat)))
        values.append(cnt)
        bar_colors.append(colors["loop"])
        types.append("Self-loop")

    for pat, cnt in trans_pairs:
        labels.append(" → ".join(map(str, pat)))
        values.append(cnt)
        bar_colors.append(colors["trans"])
        types.append("Transition")

    y = np.arange(len(labels))[::-1]  # 让最强的在最上面
    bars = axD.barh(y, values, color=bar_colors, alpha=0.9, edgecolor="white", linewidth=1.2)
    axD.set_yticks(y); axD.set_yticklabels(labels, fontsize=11)  # 增大字体
    axD.set_title(f"2-gram Top-{top_k_patterns} Self-loops vs Transitions", fontsize=16, fontweight="bold", pad=12)
    axD.set_xlabel("Frequency Count", fontsize=12)
    axD.grid(True, axis="x", alpha=0.25)
    axD.invert_yaxis()

    # 调整y轴范围以更好地利用空间
    if len(labels) > 0:
        axD.set_ylim(-0.5, len(labels) - 0.5)

    # 渐变加一点层次（轻量）
    vmax = max(values) if values else 1
    for b, c in zip(bars, bar_colors):
        x, w = b.get_x(), b.get_width()
        y0, h = b.get_y(), b.get_height()
        grad = np.linspace(0, 1, 256).reshape(1, -1)
        cmap = mcolors.LinearSegmentedColormap.from_list("bargrad", [mcolors.to_rgba(c, 0.35), mcolors.to_rgba(c, 0.95)])
        axD.imshow(grad, extent=[x, x+w, y0, y0+h], aspect="auto", cmap=cmap, alpha=0.5, zorder=0)

    # 右侧数值标注（增大字体）
    for b, v in zip(bars, values):
        axD.text(b.get_width()+vmax*0.01, b.get_y()+b.get_height()/2, f"{v:,}",
                 va="center", fontsize=11, fontweight="bold")

    # 图例调整位置和字体大小
    from matplotlib.patches import Patch
    legend_elems = [Patch(color=colors["loop"], label="Self-loop"),
                    Patch(color=colors["trans"], label="Transition")]
    axD.legend(handles=legend_elems, loc="lower right", fontsize=12, frameon=True)

    # ========== E. 下左：环形流向图（2-gram） ==========
    axE = fig.add_subplot(gs[2, 0:2])
    axE.set_title("Circular Flow (2-gram)\nNode size = Self-loop freq, Arrow width = Transition freq",
                  fontsize=13, fontweight="bold", pad=8)
    loops2 = cp2.get("self_loops", [])
    trans2 = cp2.get("transitions", [])

    # 收集出现的所有 cluster
    clusters = set()
    for p, _ in loops2 + trans2:
        clusters.update(p)
    clusters = sorted(list(clusters))
    nC = len(clusters)
    if nC > 0:
        angles = np.linspace(0, 2*np.pi, nC, endpoint=False)
        R = 5.0
        pos = {cl: (R*np.cos(ang), R*np.sin(ang)) for cl, ang in zip(clusters, angles)}

        # 画节点（大小 ~ 自循环频次）
        loop_count_map = {}
        for p, c in loops2:
            if len(p) == 2 and p[0] == p[1]:
                loop_count_map[p[0]] = max(loop_count_map.get(p[0], 0), c)
            elif len(p) == 1:
                loop_count_map[p[0]] = max(loop_count_map.get(p[0], 0), c)
        for cl in clusters:
            x, y = pos[cl]
            self_cnt = loop_count_map.get(cl, 0)
            size = 0.3 + max(500, self_cnt/500)/5000  # 下限保证可见
            circ = Circle((x, y), radius=size, color=colors["cluster"], alpha=0.85)
            axE.add_patch(circ)
            axE.text(x, y, str(cl), ha="center", va="center", fontsize=10, fontweight="bold")

        # 画前8条转移（粗细 ~ 频次）
        for (p, c) in trans2[:8]:
            if len(p) < 2: 
                continue
            s, t = p[0], p[1]
            if s in pos and t in pos:
                (x1, y1), (x2, y2) = pos[s], pos[t]
                arrow = ConnectionPatch((x1, y1), (x2, y2), "data", "data",
                                        arrowstyle="->", shrinkA=10, shrinkB=10,
                                        mutation_scale=18, fc=colors["trans"],
                                        ec=colors["trans"], alpha=0.6, linewidth=max(1.0, c/10000))
                axE.add_artist(arrow)

        axE.set_xlim(-7.5, 7.5); axE.set_ylim(-7.5, 7.5)
    axE.set_aspect("equal"); axE.axis("off")

    # ========== F. 下中：摘要表 ==========
    axF = fig.add_subplot(gs[2, 2:4])
    axF.axis("off")
    headers = ["N-gram", "Total", "Unique", "Entropy", "Repetition", "Coverage", "Theo Max"]
    table_data = []
    for n in n_values:
        s = ngram_stats[n]
        table_data.append([
            f"{n}-gram",
            f"{s['total_count']:,}",
            f"{s['unique_count']:,}",
            f"{s['entropy']:.2f}",
            f"{s['repetition_rate']:.3f}",
            f"{s['coverage']:.3f}",
            f"{s['theoretical_max']:,}",
        ])
    table = axF.table(cellText=table_data, colLabels=headers, loc="center", cellLoc="center",
                      bbox=[0.0, 0.0, 1.0, 1.0])
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.0, 1.7)
    # 表头加粗
    for j in range(len(headers)):
        table[(0, j)].set_text_props(weight="bold", color="white")
        table[(0, j)].set_facecolor(colors["primary"])

    # ========== G. 下右：关键洞察 ==========
    axG = fig.add_subplot(gs[2, 4]); axG.axis("off")
    max_prob = float(np.max(T)) if T is not None else 0.0
    most_common_2 = ngram_stats[2]["most_common"][0] if ngram_stats[2].get("most_common") else (("—", "—"), 0)
    # 简要结构化洞察（避免硬编码数值，尽量从数据推断）
    insights = [
        "Key Insights",
        "",
        "• Transition Matrix",
        f"  - Max probability: {max_prob:.3f}",
        "  - Strong self-loops & dense local transitions",
        "",
        "• N-gram Trends",
        f"  - Coverage drops from {coverages[0]:.1%} to {coverages[-1]:.1%}",
        f"  - Entropy rises from {entropies[0]:.1f} to {entropies[-1]:.1f} bits",
        f"  - Repetition stays high (≥ {min(reps):.3f})",
        "",
        "• Dominant 2-gram",
        f"  - Pattern: { '→'.join(map(str, most_common_2[0])) if isinstance(most_common_2[0], (list, tuple)) else most_common_2[0] }",
        f"  - Count: {most_common_2[1]:,}",
        "",
        "• Structure",
        "  - Self-loop nodes anchor regimes;",
        "  - Top transitions bridge subspaces."
    ]
    axG.text(0.02, 0.98, "\n".join(insights), va="top", ha="left",
             fontsize=10.5, bbox=dict(boxstyle="round,pad=0.6", facecolor="#EAF4FB", edgecolor="#D7E8F6"))

    # ======= 主标题与收尾 =======
    fig.suptitle("Time Series Grammar — Unified Dashboard", fontsize=18, fontweight="bold", y=0.98)
    plt.subplots_adjust(top=0.92, bottom=0.05, left=0.04, right=0.97)

    # 保存
    save_dir.mkdir(parents=True, exist_ok=True)
    png_path = save_dir / "UNIFIED_grammar_dashboard.png"
    pdf_path = save_dir / "UNIFIED_grammar_dashboard.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor="white")
    return fig, png_path, pdf_path


def main():
    print("Loading inputs...")
    ngram_stats, transition_results = load_ngram_and_transition()
    categorized = load_corrected_patterns()

    out_dir = Path(__file__).parent

    print("Building unified dashboard...")
    fig, png_path, pdf_path = create_unified_grammar_dashboard(
        ngram_stats, transition_results, categorized, out_dir, top_k_patterns=10
    )

    print("Saved:")
    print(f"  PNG: {png_path}")
    print(f"  PDF: {pdf_path}")
    plt.show()


if __name__ == "__main__":
    main()
