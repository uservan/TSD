"""
Simple curve plot showing the non-linear trend bonus function.
Clean version suitable for paper figures.
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['mathtext.fontset'] = 'stix'


def compute_bonus(matches, trend=0.05, bonus_weight=0.02, min_matches=2, max_bonus=0.08, trend_weight=0.5):
    """Compute bonus given matches and trend."""
    if matches < min_matches:
        return 0.0
    raw = bonus_weight * matches * (1 + trend_weight * max(0, trend))
    return min(raw, max_bonus)


def plot_simple_curve(save_path="exp_results/trend_nonlinear_curve.pdf"):
    """
    Single clean curve showing non-linear bonus function.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    matches = np.linspace(0, 8, 200)
    trend = 0.05

    # Compute bonus
    bonuses = np.array([compute_bonus(m, trend) for m in matches])

    # Plot the curve
    ax.plot(matches, bonuses, '-', color='#2ecc71', linewidth=3)

    # Fill regions with different colors
    # Dead zone (m < 2)
    mask_dead = matches < 2
    ax.fill_between(matches[mask_dead], 0, 0.09, alpha=0.15, color='#e74c3c')

    # Linear zone (2 <= m < saturation)
    sat_point = 0.08 / (0.02 * (1 + 0.5 * 0.05))  # Where it hits max
    mask_linear = (matches >= 2) & (matches < sat_point)
    ax.fill_between(matches[mask_linear], 0, bonuses[mask_linear], alpha=0.2, color='#2ecc71')

    # Saturation zone
    mask_sat = matches >= sat_point
    ax.fill_between(matches[mask_sat], 0, bonuses[mask_sat], alpha=0.2, color='#f39c12')

    # Threshold lines
    ax.axvline(x=2, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axhline(y=0.08, color='#f39c12', linestyle='--', linewidth=1.5, alpha=0.8)

    # Region labels
    ax.text(1, 0.075, 'Dead\nZone', ha='center', va='top', fontsize=11,
            color='#e74c3c', fontweight='bold')
    ax.text(3, 0.04, 'Linear\nGrowth', ha='center', va='center', fontsize=11,
            color='#27ae60', fontweight='bold')
    ax.text(6.5, 0.07, 'Saturation', ha='center', va='center', fontsize=11,
            color='#e67e22', fontweight='bold')

    # Parameter annotations
    ax.annotate('$m_{min}$', xy=(2, 0), xytext=(2.3, 0.01), fontsize=11, color='#e74c3c')
    ax.annotate('$b_{max}$', xy=(8, 0.08), xytext=(7.5, 0.085), fontsize=11, color='#f39c12')

    ax.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 0.095)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_curve_with_formula(save_path="exp_results/trend_nonlinear_formula.pdf"):
    """
    Curve with formula annotations for each region.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    matches = np.linspace(0, 10, 300)
    trend = 0.05

    # Raw and capped bonus
    raw_bonus = np.where(matches >= 2, 0.02 * matches * (1 + 0.5 * trend), 0)
    capped_bonus = np.minimum(raw_bonus, 0.08)

    # Plot
    ax.plot(matches, raw_bonus, '--', color='#bdc3c7', linewidth=2, label='Uncapped')
    ax.plot(matches, capped_bonus, '-', color='#2ecc71', linewidth=3, label='Final bonus')

    # Threshold lines
    ax.axvline(x=2, color='#e74c3c', linestyle=':', linewidth=2)
    ax.axhline(y=0.08, color='#f39c12', linestyle=':', linewidth=2)

    # Formula boxes
    # Region 1: Dead zone
    ax.annotate('$b = 0$', xy=(1, 0.005), fontsize=14, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fadbd8', edgecolor='#e74c3c'))

    # Region 2: Linear
    ax.annotate('$b = \\omega m (1 + \\lambda \\cdot \\mathrm{trend})$',
                xy=(4, 0.055), fontsize=12, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#d5f5e3', edgecolor='#27ae60'))

    # Region 3: Saturation
    ax.annotate('$b = b_{max}$', xy=(8, 0.075), fontsize=14, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdebd0', edgecolor='#f39c12'))

    # Arrows pointing to regions
    ax.annotate('', xy=(2, 0.04), xytext=(1, 0.02),
                arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))
    ax.annotate('', xy=(5.5, 0.08), xytext=(8, 0.065),
                arrowprops=dict(arrowstyle='->', color='#f39c12', lw=1.5))

    ax.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Title with parameters
    ax.set_title('Non-linear Trend Bonus: $\\omega=0.02$, $\\lambda=0.5$, $m_{min}=2$, $b_{max}=0.08$',
                fontsize=11, color='gray')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_multiple_trends(save_path="exp_results/trend_nonlinear_multi.pdf"):
    """
    Show curves for different trend values.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    matches = np.linspace(0, 8, 200)

    # Different trend values
    trends = [0.0, 0.05, 0.10, 0.15]
    colors = ['#95a5a6', '#3498db', '#2ecc71', '#e74c3c']

    for trend, color in zip(trends, colors):
        bonuses = np.array([compute_bonus(m, trend) for m in matches])
        ax.plot(matches, bonuses, '-', color=color, linewidth=2.5,
                label=f'trend = {trend:.2f}')

    # Threshold lines
    ax.axvline(x=2, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=0.08, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)

    # Annotations
    ax.text(2.1, 0.085, '$m_{min}=2$', fontsize=10, color='gray')
    ax.text(0.1, 0.081, '$b_{max}$', fontsize=10, color='gray')

    ax.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax.set_title('Trend Bonus for Different Trend Values', fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 0.095)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    plot_simple_curve("exp_results/trend_nonlinear_curve.pdf")
    plot_curve_with_formula("exp_results/trend_nonlinear_formula.pdf")
    plot_multiple_trends("exp_results/trend_nonlinear_multi.pdf")

    print("\nGenerated:")
    print("1. trend_nonlinear_curve.pdf - 简洁版曲线图")
    print("2. trend_nonlinear_formula.pdf - 带公式标注的曲线图")
    print("3. trend_nonlinear_multi.pdf - 不同trend值的曲线对比")
