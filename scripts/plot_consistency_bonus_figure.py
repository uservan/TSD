"""
Generate a clean, publication-ready figure illustrating the Consistency Bonus mechanism.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['mathtext.fontset'] = 'stix'


def plot_consistency_bonus_v1(save_path="exp_results/consistency_bonus_figure.pdf"):
    """
    Clean figure showing confidence progression and bonus reward.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Title
    ax.text(6, 5.5, 'Trend-Aware Consistency Bonus', fontsize=16, fontweight='bold',
            ha='center', va='center')

    # Confidence values and colors
    confs = [0.65, 0.72, 0.81]
    colors = ['#FDEBD0', '#F5B041', '#E67E22']  # Light to dark orange
    labels = ['$t-2$', '$t-1$', '$t$']

    # Draw three confidence boxes
    box_width = 2.0
    box_height = 2.5
    start_x = 1.0
    gap = 0.5
    base_y = 1.5

    for i, (conf, color, label) in enumerate(zip(confs, colors, labels)):
        x = start_x + i * (box_width + gap)

        # Box
        rect = FancyBboxPatch((x, base_y), box_width, box_height * conf,
                              boxstyle="round,pad=0.02,rounding_size=0.1",
                              facecolor=color, edgecolor='#B7950B', linewidth=2)
        ax.add_patch(rect)

        # Confidence value inside box
        ax.text(x + box_width/2, base_y + box_height * conf / 2, f'{conf}',
                ha='center', va='center', fontsize=14, fontweight='bold', color='white')

        # Step label below
        ax.text(x + box_width/2, base_y - 0.3, label, ha='center', va='top', fontsize=12)

        # c_t label further below
        ax.text(x + box_width/2, base_y - 0.6, f'$c_{{{label[1:]}}}$', ha='center', va='top', fontsize=11, color='#666')

    # Draw delta arrows between boxes
    deltas = [0.07, 0.09]
    for i, delta in enumerate(deltas):
        x1 = start_x + (i + 1) * (box_width + gap) - gap/2 - 0.3
        x2 = start_x + (i + 1) * (box_width + gap) - gap/2 + 0.3
        y = base_y + box_height * 0.85

        # Arrow
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                   arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=2))
        # Delta value
        ax.text((x1 + x2)/2, y + 0.25, f'+{delta}', ha='center', va='bottom',
               fontsize=10, color='#E74C3C', fontweight='bold')

    # Arrow pointing to bonus
    arrow_start_x = start_x + 3 * (box_width + gap) - gap + 0.2
    arrow_end_x = arrow_start_x + 1.0
    arrow_y = base_y + box_height * 0.5

    ax.annotate('', xy=(arrow_end_x, arrow_y), xytext=(arrow_start_x, arrow_y),
               arrowprops=dict(arrowstyle='->', color='#27AE60', lw=3))

    # Bonus box (dashed green)
    bonus_x = arrow_end_x + 0.3
    bonus_value = 0.062
    bonus_height = box_height * 0.6

    rect_bonus = FancyBboxPatch((bonus_x, base_y + 0.3), box_width * 0.8, bonus_height,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor='#D5F5E3', edgecolor='#27AE60',
                                linewidth=2, linestyle='--')
    ax.add_patch(rect_bonus)

    # Bonus value
    ax.text(bonus_x + box_width * 0.4, base_y + 0.3 + bonus_height/2, f'+{bonus_value:.3f}',
           ha='center', va='center', fontsize=13, fontweight='bold', color='#27AE60')

    # Bonus label
    ax.text(bonus_x + box_width * 0.4, base_y - 0.3, 'Bonus', ha='center', va='top', fontsize=12)
    ax.text(bonus_x + box_width * 0.4, base_y - 0.6, '$b_t$', ha='center', va='top', fontsize=11, color='#666')

    # Threshold line
    threshold = 0.9
    threshold_y = base_y + box_height * threshold
    ax.axhline(y=threshold_y, xmin=0.05, xmax=0.72, color='#E74C3C', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.text(0.3, threshold_y + 0.1, r'$\tau = 0.9$', fontsize=10, color='#E74C3C')

    # Formula box at bottom
    formula_y = 0.5
    formula_text = r'$b_t = \omega \cdot m \cdot (1 + \lambda \cdot \mathrm{trend})$'
    ax.text(4.5, formula_y, formula_text, fontsize=13, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.4', facecolor='#F8F9FA', edgecolor='#BDC3C7', linewidth=1.5))

    # Calculation example
    calc_text = r'$= 0.02 \times 3 \times (1 + 0.5 \times 0.08) = 0.062$'
    ax.text(9.5, formula_y, calc_text, fontsize=11, ha='center', va='center', color='#666')

    # Info text
    info_y = 0.9
    ax.text(2.5, info_y, r'$m = 3$ (consecutive $\uparrow$)', fontsize=10, ha='center', color='#666')
    ax.text(6.5, info_y, r'trend $= 0.08$', fontsize=10, ha='center', color='#666')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_consistency_bonus_v2(save_path="exp_results/consistency_bonus_clean.pdf"):
    """
    Even cleaner version - more similar to the user's original style.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # Title
    ax.text(5.5, 4.6, 'Consistency Bonus', fontsize=15, fontweight='bold', ha='center')

    # Box parameters
    confs = [0.65, 0.75, 0.85]
    alphas = [0.4, 0.65, 0.9]  # Increasing opacity
    base_color = '#F39C12'

    box_width = 2.0
    box_heights = [1.8, 2.2, 2.6]  # Increasing heights
    start_x = 0.8
    gap = 0.3
    base_y = 1.2

    # Draw confidence boxes
    for i, (conf, alpha, h) in enumerate(zip(confs, alphas, box_heights)):
        x = start_x + i * (box_width + gap)

        # Main box
        rect = FancyBboxPatch((x, base_y), box_width, h,
                              boxstyle="round,pad=0.01,rounding_size=0.05",
                              facecolor=base_color, alpha=alpha,
                              edgecolor='none')
        ax.add_patch(rect)

        # Confidence value
        ax.text(x + box_width/2, base_y + h/2, f'{conf}',
                ha='center', va='center', fontsize=12, fontweight='bold',
                color='white' if alpha > 0.5 else '#333')

    # Small connecting arrows
    for i in range(2):
        x = start_x + (i + 1) * (box_width + gap) - gap/2
        ax.annotate('', xy=(x + 0.1, base_y + 1.5), xytext=(x - 0.1, base_y + 1.5),
                   arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.5))

    # Arrow to bonus
    arrow_x = start_x + 3 * (box_width + gap)
    ax.annotate('', xy=(arrow_x + 0.8, base_y + 1.3), xytext=(arrow_x, base_y + 1.3),
               arrowprops=dict(arrowstyle='->', color='#27AE60', lw=2.5))

    # Bonus boxes (two stacked, showing increase)
    bonus_x = arrow_x + 1.0

    # Small bonus box
    rect1 = FancyBboxPatch((bonus_x, base_y), 1.2, 0.8,
                           boxstyle="round,pad=0.01,rounding_size=0.05",
                           facecolor='#27AE60', alpha=0.5, edgecolor='none')
    ax.add_patch(rect1)

    # Larger bonus box (dashed, showing potential)
    rect2 = FancyBboxPatch((bonus_x + 1.4, base_y), 1.2, 1.6,
                           boxstyle="round,pad=0.01,rounding_size=0.05",
                           facecolor='#D5F5E3', edgecolor='#27AE60',
                           linewidth=2, linestyle='--')
    ax.add_patch(rect2)

    # Labels
    ax.text(bonus_x + 0.6, base_y + 0.4, '$b_{t-1}$', ha='center', va='center', fontsize=10, color='white')
    ax.text(bonus_x + 2.0, base_y + 0.8, '$b_t$', ha='center', va='center', fontsize=11, color='#27AE60', fontweight='bold')

    # Formula
    ax.text(5.5, 0.5, r'$b_t = \omega \cdot m \cdot (1 + \lambda \cdot \mathrm{trend}), \quad m \geq m_{min}$',
           fontsize=11, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#BDC3C7'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_consistency_bonus_v3(save_path="exp_results/consistency_bonus_minimal.pdf"):
    """
    Minimal version matching the user's original style more closely.
    """
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis('off')

    # Light grid background (optional)
    for i in np.arange(0, 10.5, 0.5):
        ax.axvline(x=i, color='#E8E8E8', linewidth=0.5, zorder=0)
    for i in np.arange(0, 4.5, 0.5):
        ax.axhline(y=i, color='#E8E8E8', linewidth=0.5, zorder=0)

    # Title
    ax.text(5, 3.9, 'Consistency Bonus', fontsize=14, fontweight='bold', ha='center')

    # Three confidence boxes with increasing intensity
    base_y = 0.8
    box_width = 1.8
    gap = 0.2
    start_x = 0.8

    # Heights represent confidence levels
    heights = [1.6, 2.0, 2.4]
    alphas = [0.5, 0.7, 0.9]

    for i, (h, alpha) in enumerate(zip(heights, alphas)):
        x = start_x + i * (box_width + gap)
        rect = FancyBboxPatch((x, base_y), box_width, h,
                              boxstyle="round,pad=0.02,rounding_size=0.08",
                              facecolor='#F5B041', alpha=alpha, edgecolor='none')
        ax.add_patch(rect)

    # Bonus boxes on the right
    bonus_x = start_x + 3 * (box_width + gap) + 0.3

    # Small bonus
    rect1 = FancyBboxPatch((bonus_x, base_y), 1.0, 0.9,
                           boxstyle="round,pad=0.02,rounding_size=0.08",
                           facecolor='#58D68D', alpha=0.6, edgecolor='none')
    ax.add_patch(rect1)

    # Larger bonus (dashed outline showing growth)
    rect2 = FancyBboxPatch((bonus_x + 1.2, base_y), 1.0, 1.8,
                           boxstyle="round,pad=0.02,rounding_size=0.08",
                           facecolor='#D5F5E3', edgecolor='#27AE60',
                           linewidth=2, linestyle=(0, (5, 3)))
    ax.add_patch(rect2)

    # Simple formula below
    ax.text(5, 0.3, r'$b = \omega \cdot m \cdot (1 + \lambda \cdot \Delta c)$',
           fontsize=11, ha='center', va='center')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    plot_consistency_bonus_v1("exp_results/consistency_bonus_figure.pdf")
    plot_consistency_bonus_v2("exp_results/consistency_bonus_clean.pdf")
    plot_consistency_bonus_v3("exp_results/consistency_bonus_minimal.pdf")

    print("\nGenerated 3 versions:")
    print("1. consistency_bonus_figure.pdf - 详细版，带公式计算")
    print("2. consistency_bonus_clean.pdf - 简洁版")
    print("3. consistency_bonus_minimal.pdf - 极简版，最接近原图风格")
