"""
Clean, publication-ready figure for Consistency Bonus.
Fixed text rendering issues.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'


def plot_consistency_bonus_final(save_path="exp_results/consistency_bonus_final.pdf"):
    """
    Final clean version with proper annotations.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.5)
    ax.axis('off')

    # Light grid
    for i in np.arange(0, 12.5, 0.5):
        ax.axvline(x=i, color='#F0F0F0', linewidth=0.5, zorder=0)
    for i in np.arange(0, 5.5, 0.5):
        ax.axhline(y=i, color='#F0F0F0', linewidth=0.5, zorder=0)

    # Title
    ax.text(6, 5.1, 'Consistency Bonus', fontsize=16, fontweight='bold', ha='center')

    # Parameters
    confs = [0.65, 0.72, 0.81]
    alphas = [0.45, 0.65, 0.9]
    base_color = '#F5B041'

    box_width = 2.0
    heights = [1.8, 2.1, 2.5]  # Increasing heights
    start_x = 1.0
    gap = 0.3
    base_y = 1.3

    # Draw three confidence boxes
    for i, (conf, alpha, h) in enumerate(zip(confs, alphas, heights)):
        x = start_x + i * (box_width + gap)

        rect = FancyBboxPatch((x, base_y), box_width, h,
                              boxstyle="round,pad=0.02,rounding_size=0.1",
                              facecolor=base_color, alpha=alpha, edgecolor='none')
        ax.add_patch(rect)

        # Confidence value
        ax.text(x + box_width/2, base_y + h/2, f'{conf}',
                ha='center', va='center', fontsize=14, fontweight='bold',
                color='white' if alpha > 0.5 else '#666')

    # Delta arrows between boxes
    for i in range(2):
        x_mid = start_x + (i + 1) * (box_width + gap) - gap/2
        y_arrow = base_y + 2.8
        delta = confs[i+1] - confs[i]

        ax.annotate('', xy=(x_mid + 0.15, y_arrow), xytext=(x_mid - 0.15, y_arrow),
                   arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=2))
        ax.text(x_mid, y_arrow + 0.25, f'+{delta:.2f}', ha='center', fontsize=10,
                color='#E74C3C', fontweight='bold')

    # Step labels below boxes
    labels = ['t-2', 't-1', 't']
    for i, label in enumerate(labels):
        x = start_x + i * (box_width + gap) + box_width/2
        ax.text(x, base_y - 0.35, f'Step {label}', ha='center', fontsize=10, color='#666')

    # Arrow to bonus
    arrow_x_start = start_x + 3 * (box_width + gap) - 0.1
    arrow_x_end = arrow_x_start + 0.9
    ax.annotate('', xy=(arrow_x_end, base_y + 1.2), xytext=(arrow_x_start, base_y + 1.2),
               arrowprops=dict(arrowstyle='->', color='#27AE60', lw=3))

    # Bonus boxes
    bonus_x = arrow_x_end + 0.3

    # Small bonus (previous)
    rect1 = FancyBboxPatch((bonus_x, base_y), 1.0, 0.9,
                           boxstyle="round,pad=0.02,rounding_size=0.1",
                           facecolor='#58D68D', alpha=0.6, edgecolor='none')
    ax.add_patch(rect1)

    # Large bonus (current, dashed)
    rect2 = FancyBboxPatch((bonus_x + 1.2, base_y), 1.2, 1.9,
                           boxstyle="round,pad=0.02,rounding_size=0.1",
                           facecolor='#D5F5E3', edgecolor='#27AE60',
                           linewidth=2.5, linestyle='--')
    ax.add_patch(rect2)

    # Bonus label
    ax.text(bonus_x + 1.8, base_y + 0.95, '+0.06', ha='center', va='center',
            fontsize=12, fontweight='bold', color='#27AE60')
    ax.text(bonus_x + 1.2, base_y - 0.35, 'Bonus', ha='center', fontsize=10, color='#666')

    # Formula box at bottom
    formula = r'$b_t = \omega \cdot m \cdot (1 + \lambda \cdot \mathrm{trend})$'
    ax.text(6, 0.5, formula, fontsize=13, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#CCC', linewidth=1))

    # Info annotations
    ax.text(3.5, 4.6, r'$m=3$ consecutive increases', fontsize=10, ha='center', color='#888')
    ax.text(8, 4.6, r'trend $= 0.08$', fontsize=10, ha='center', color='#888')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_consistency_bonus_simple(save_path="exp_results/consistency_bonus_simple.pdf"):
    """
    Simpler version - closer to user's original.
    """
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.8)
    ax.axis('off')

    # Light grid
    for i in np.arange(0, 11.5, 0.5):
        ax.axvline(x=i, color='#F0F0F0', linewidth=0.5, zorder=0)
    for i in np.arange(0, 5, 0.5):
        ax.axhline(y=i, color='#F0F0F0', linewidth=0.5, zorder=0)

    # Title
    ax.text(5.5, 4.4, 'Consistency Bonus', fontsize=15, fontweight='bold', ha='center')

    # Confidence boxes
    base_y = 1.0
    box_width = 1.9
    heights = [1.6, 2.0, 2.5]
    alphas = [0.45, 0.65, 0.9]
    start_x = 0.8
    gap = 0.25

    for i, (h, alpha) in enumerate(zip(heights, alphas)):
        x = start_x + i * (box_width + gap)
        rect = FancyBboxPatch((x, base_y), box_width, h,
                              boxstyle="round,pad=0.02,rounding_size=0.1",
                              facecolor='#F5B041', alpha=alpha, edgecolor='none')
        ax.add_patch(rect)

    # Small arrows between boxes
    for i in range(2):
        x = start_x + (i+1) * (box_width + gap) - gap/2
        ax.annotate('', xy=(x+0.1, base_y + 1.4), xytext=(x-0.1, base_y + 1.4),
                   arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5))

    # Arrow to bonus area
    arrow_x = start_x + 3 * (box_width + gap)
    ax.annotate('', xy=(arrow_x + 0.6, base_y + 1.2), xytext=(arrow_x, base_y + 1.2),
               arrowprops=dict(arrowstyle='->', color='#27AE60', lw=2.5))

    # Bonus boxes
    bonus_x = arrow_x + 0.8

    # Small
    rect1 = FancyBboxPatch((bonus_x, base_y), 0.9, 0.8,
                           boxstyle="round,pad=0.02,rounding_size=0.1",
                           facecolor='#58D68D', alpha=0.55, edgecolor='none')
    ax.add_patch(rect1)

    # Large (dashed)
    rect2 = FancyBboxPatch((bonus_x + 1.1, base_y), 1.0, 1.7,
                           boxstyle="round,pad=0.02,rounding_size=0.1",
                           facecolor='#D5F5E3', edgecolor='#27AE60',
                           linewidth=2, linestyle='--')
    ax.add_patch(rect2)

    # Formula
    ax.text(5.5, 0.4, r'$b = \omega \cdot m \cdot (1 + \lambda \cdot \Delta c)$',
           fontsize=12, ha='center')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    plot_consistency_bonus_final("exp_results/consistency_bonus_final.pdf")
    plot_consistency_bonus_simple("exp_results/consistency_bonus_simple.pdf")

    print("\nGenerated:")
    print("1. consistency_bonus_final.pdf - 带详细标注")
    print("2. consistency_bonus_simple.pdf - 简洁版")
