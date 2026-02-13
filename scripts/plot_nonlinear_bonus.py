"""
Visualize the non-linear characteristics of the Trend-Aware Bonus mechanism.
Creates scatter plots, 3D surfaces, and heatmaps to illustrate the non-linearity.
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'


def compute_bonus(matches, trend, bonus_weight=0.02, min_matches=2, max_bonus=0.08, trend_weight=0.5):
    """Compute bonus given matches and trend."""
    if matches < min_matches:
        return 0.0
    raw = bonus_weight * matches * (1 + trend_weight * max(0, trend))
    return min(raw, max_bonus)


def plot_nonlinear_scatter(save_path="exp_results/nonlinear_scatter.pdf"):
    """
    Scatter plot showing input-output relationship with non-linearity highlighted.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # ============== (a) Bonus vs Matches (with threshold) ==============
    ax1 = axes[0]

    matches = np.arange(0, 10, 0.1)
    trend = 0.05  # Fixed trend

    bonuses = [compute_bonus(m, trend) for m in matches]

    # Color by region
    colors = ['#e74c3c' if m < 2 else ('#f39c12' if compute_bonus(m, trend) >= 0.08 else '#2ecc71')
              for m in matches]

    ax1.scatter(matches, bonuses, c=colors, s=50, alpha=0.7, edgecolors='black', linewidths=0.5)

    # Add region labels
    ax1.axvline(x=2, color='gray', linestyle='--', linewidth=2, alpha=0.7)
    ax1.axhline(y=0.08, color='red', linestyle='--', linewidth=2, alpha=0.7)

    # Annotations
    ax1.annotate('Dead Zone\n(no bonus)', xy=(1, 0.01), fontsize=10, ha='center',
                color='#e74c3c', fontweight='bold')
    ax1.annotate('Linear\nGrowth', xy=(3, 0.04), fontsize=10, ha='center',
                color='#2ecc71', fontweight='bold')
    ax1.annotate('Saturation\n(capped)', xy=(7, 0.075), fontsize=10, ha='center',
                color='#f39c12', fontweight='bold')

    ax1.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax1.set_ylabel('Bonus ($b$)', fontsize=12)
    ax1.set_title('(a) Bonus vs Matches\n(trend=0.05 fixed)', fontweight='bold')
    ax1.set_ylim(-0.005, 0.10)
    ax1.grid(True, alpha=0.3)

    # ============== (b) Bonus vs Trend (different matches) ==============
    ax2 = axes[1]

    trends = np.linspace(-0.1, 0.2, 100)
    match_values = [2, 3, 4, 5]
    colors_line = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

    for m, color in zip(match_values, colors_line):
        bonuses = [compute_bonus(m, t) for t in trends]
        ax2.plot(trends, bonuses, '-', color=color, linewidth=2.5, label=f'm={m}')
        # Mark where trend becomes effective (trend > 0)
        ax2.scatter([0], [compute_bonus(m, 0)], color=color, s=100, zorder=5, marker='o')

    ax2.axvline(x=0, color='gray', linestyle=':', linewidth=2, alpha=0.7)
    ax2.axhline(y=0.08, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='$b_{max}$')

    ax2.annotate('Negative trend\n(no extra boost)', xy=(-0.07, 0.02), fontsize=9,
                ha='center', color='gray')
    ax2.annotate('Positive trend\n(amplified bonus)', xy=(0.12, 0.02), fontsize=9,
                ha='center', color='#2ecc71')

    ax2.set_xlabel('Trend', fontsize=12)
    ax2.set_ylabel('Bonus ($b$)', fontsize=12)
    ax2.set_title('(b) Bonus vs Trend\n(different match counts)', fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.set_ylim(-0.005, 0.10)
    ax2.grid(True, alpha=0.3)

    # ============== (c) Combined scatter showing all non-linearities ==============
    ax3 = axes[2]

    # Generate random samples
    np.random.seed(42)
    n_samples = 500
    matches_rand = np.random.uniform(0, 8, n_samples)
    trends_rand = np.random.uniform(-0.05, 0.15, n_samples)

    bonuses_rand = [compute_bonus(m, t) for m, t in zip(matches_rand, trends_rand)]

    # Color by bonus value
    scatter = ax3.scatter(matches_rand, trends_rand, c=bonuses_rand, cmap='RdYlGn',
                         s=40, alpha=0.7, edgecolors='black', linewidths=0.3)
    plt.colorbar(scatter, ax=ax3, label='Bonus')

    # Mark threshold boundaries
    ax3.axvline(x=2, color='red', linestyle='--', linewidth=2, label='$m_{min}=2$')
    ax3.axhline(y=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)

    ax3.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax3.set_ylabel('Trend', fontsize=12)
    ax3.set_title('(c) Bonus Landscape\n(color = bonus value)', fontweight='bold')
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_3d_surface(save_path="exp_results/nonlinear_3d_surface.pdf"):
    """
    3D surface plot showing bonus as function of (matches, trend).
    """
    fig = plt.figure(figsize=(12, 5))

    # Create meshgrid
    matches = np.linspace(0, 8, 50)
    trends = np.linspace(-0.05, 0.15, 50)
    M, T = np.meshgrid(matches, trends)

    # Compute bonus for each point
    B = np.zeros_like(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            B[i, j] = compute_bonus(M[i, j], T[i, j])

    # ============== (a) 3D Surface ==============
    ax1 = fig.add_subplot(121, projection='3d')

    # Custom colormap
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    cmap = LinearSegmentedColormap.from_list('bonus_cmap', colors)

    surf = ax1.plot_surface(M, T, B, cmap=cmap, alpha=0.8, edgecolor='none')

    # Add wireframe for clarity
    ax1.plot_wireframe(M, T, B, color='black', alpha=0.1, linewidth=0.5)

    ax1.set_xlabel('Matches ($m$)', fontsize=11)
    ax1.set_ylabel('Trend', fontsize=11)
    ax1.set_zlabel('Bonus ($b$)', fontsize=11)
    ax1.set_title('(a) 3D Bonus Surface', fontweight='bold')

    # Highlight the threshold plane
    ax1.plot([2, 2], [-0.05, 0.15], [0, 0], 'r--', linewidth=2, label='$m_{min}$')
    ax1.plot([0, 8], [0, 0], [0, 0], 'gray', linestyle=':', linewidth=1.5)

    fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=10, label='Bonus')

    # ============== (b) Contour plot (top view) ==============
    ax2 = fig.add_subplot(122)

    contour = ax2.contourf(M, T, B, levels=20, cmap=cmap)
    ax2.contour(M, T, B, levels=[0.02, 0.04, 0.06, 0.08], colors='black', linewidths=1)

    # Mark regions
    ax2.axvline(x=2, color='red', linestyle='--', linewidth=2, label='$m_{min}=2$')
    ax2.axhline(y=0, color='gray', linestyle=':', linewidth=1.5)

    # Add region labels
    ax2.text(1, 0.05, 'Dead\nZone', fontsize=10, ha='center', color='white', fontweight='bold')
    ax2.text(5, 0.10, 'Saturation', fontsize=10, ha='center', color='white', fontweight='bold')
    ax2.text(3.5, -0.02, 'Linear Growth', fontsize=10, ha='center', color='black', fontweight='bold')

    ax2.set_xlabel('Matches ($m$)', fontsize=12)
    ax2.set_ylabel('Trend', fontsize=12)
    ax2.set_title('(b) Contour Plot (Top View)', fontweight='bold')
    ax2.legend(loc='upper left')

    fig.colorbar(contour, ax=ax2, label='Bonus')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_piecewise_nonlinear(save_path="exp_results/nonlinear_piecewise.pdf"):
    """
    Show the piecewise non-linear function clearly.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ============== (a) Piecewise function illustration ==============
    ax1 = axes[0]

    matches = np.linspace(0, 10, 200)
    trend = 0.05

    # Raw bonus (before capping)
    raw_bonus = np.where(matches >= 2,
                        0.02 * matches * (1 + 0.5 * trend),
                        0)
    # Capped bonus
    capped_bonus = np.minimum(raw_bonus, 0.08)

    ax1.plot(matches, raw_bonus, '--', color='#95a5a6', linewidth=2, label='Raw bonus (uncapped)')
    ax1.plot(matches, capped_bonus, '-', color='#2ecc71', linewidth=3, label='Final bonus (capped)')

    # Highlight regions
    ax1.fill_between(matches[matches < 2], 0, 0.12, alpha=0.2, color='#e74c3c', label='Dead zone')
    ax1.fill_between(matches[matches >= 2], capped_bonus[matches >= 2], raw_bonus[matches >= 2],
                    alpha=0.3, color='#f39c12', label='Capped region')

    ax1.axvline(x=2, color='#e74c3c', linestyle='--', linewidth=2)
    ax1.axhline(y=0.08, color='red', linestyle='--', linewidth=2)

    # Annotations
    ax1.annotate('$m_{min}=2$', xy=(2, 0.10), fontsize=11, ha='center', color='#e74c3c')
    ax1.annotate('$b_{max}=0.08$', xy=(9, 0.082), fontsize=11, ha='center', color='red')

    # Formula annotations
    ax1.text(0.5, 0.05, '$b=0$', fontsize=12, ha='center',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.text(3.5, 0.03, '$b=\\omega \\cdot m \\cdot (1+\\lambda t)$', fontsize=11, ha='center',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.text(7, 0.065, '$b=b_{max}$', fontsize=12, ha='center',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax1.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax1.set_ylabel('Bonus', fontsize=12)
    ax1.set_title('(a) Piecewise Non-linear Function', fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.set_ylim(-0.01, 0.12)
    ax1.set_xlim(0, 10)
    ax1.grid(True, alpha=0.3)

    # ============== (b) Gradient/derivative showing non-linearity ==============
    ax2 = axes[1]

    # Compute numerical gradient
    dm = matches[1] - matches[0]
    gradient = np.gradient(capped_bonus, dm)

    ax2.plot(matches, gradient, '-', color='#3498db', linewidth=2.5)
    ax2.fill_between(matches, 0, gradient, alpha=0.3, color='#3498db')

    # Mark discontinuities
    ax2.axvline(x=2, color='#e74c3c', linestyle='--', linewidth=2, label='Threshold')

    # Find saturation point
    sat_idx = np.argmax(capped_bonus >= 0.079)
    if sat_idx > 0:
        ax2.axvline(x=matches[sat_idx], color='#f39c12', linestyle='--', linewidth=2, label='Saturation')

    ax2.annotate('Jump at\n$m_{min}$', xy=(2.2, 0.018), fontsize=10, color='#e74c3c', fontweight='bold')
    ax2.annotate('Drop to 0\nat saturation', xy=(4.5, 0.005), fontsize=10, color='#f39c12', fontweight='bold')

    ax2.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax2.set_ylabel('$\\frac{db}{dm}$ (Gradient)', fontsize=12)
    ax2.set_title('(b) Gradient Shows Non-linearity', fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_ylim(-0.005, 0.03)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_comparison_linear_vs_nonlinear(save_path="exp_results/linear_vs_nonlinear.pdf"):
    """
    Compare linear bonus function vs our non-linear design.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    matches = np.linspace(0, 10, 200)

    # ============== (a) Linear (naive) approach ==============
    ax1 = axes[0]

    linear_bonus = 0.01 * matches  # Simple linear

    ax1.plot(matches, linear_bonus, '-', color='#e74c3c', linewidth=3, label='Linear: $b = 0.01 \\cdot m$')
    ax1.fill_between(matches, 0, linear_bonus, alpha=0.3, color='#e74c3c')

    # Problems with linear
    ax1.annotate('Problem 1:\nBonus even for\nm=1 (unstable)', xy=(1, 0.015), fontsize=10,
                ha='center', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
    ax1.annotate('Problem 2:\nUnbounded growth\n(too aggressive)', xy=(8, 0.09), fontsize=10,
                ha='center', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    ax1.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax1.set_ylabel('Bonus', fontsize=12)
    ax1.set_title('(a) Linear Approach (Problematic)', fontweight='bold', color='#e74c3c')
    ax1.legend(loc='upper left')
    ax1.set_ylim(0, 0.12)
    ax1.grid(True, alpha=0.3)

    # ============== (b) Our non-linear approach ==============
    ax2 = axes[1]

    our_bonus = np.array([compute_bonus(m, 0.05) for m in matches])

    ax2.plot(matches, our_bonus, '-', color='#2ecc71', linewidth=3,
            label='Ours: Piecewise non-linear')
    ax2.fill_between(matches, 0, our_bonus, alpha=0.3, color='#2ecc71')

    # Benefits
    ax2.annotate('Benefit 1:\nNo bonus for\nunstable trends', xy=(1, 0.015), fontsize=10,
                ha='center', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    ax2.annotate('Benefit 2:\nBounded growth\n(controlled)', xy=(7, 0.065), fontsize=10,
                ha='center', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    ax2.axvline(x=2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax2.axhline(y=0.08, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

    ax2.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax2.set_ylabel('Bonus', fontsize=12)
    ax2.set_title('(b) Our Non-linear Approach (Robust)', fontweight='bold', color='#2ecc71')
    ax2.legend(loc='upper left')
    ax2.set_ylim(0, 0.12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    # Generate all visualizations
    plot_nonlinear_scatter("exp_results/nonlinear_scatter.pdf")
    plot_3d_surface("exp_results/nonlinear_3d_surface.pdf")
    plot_piecewise_nonlinear("exp_results/nonlinear_piecewise.pdf")
    plot_comparison_linear_vs_nonlinear("exp_results/linear_vs_nonlinear.pdf")

    print("\nGenerated non-linear visualizations:")
    print("1. nonlinear_scatter.pdf - Scatter plots showing input-output relationship")
    print("2. nonlinear_3d_surface.pdf - 3D surface and contour plot")
    print("3. nonlinear_piecewise.pdf - Piecewise function and gradient")
    print("4. linear_vs_nonlinear.pdf - Comparison with naive linear approach")
