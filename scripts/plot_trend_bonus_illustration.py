"""
Illustrate the Trend-Aware Bonus mechanism.
Shows how bonus is calculated from confidence history with non-linear characteristics.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'


def compute_trend_bonus(conf_history, bonus_weight=0.02, min_matches=2, max_bonus=0.08, trend_weight=0.5):
    """
    Compute trend bonus based on confidence history.

    Args:
        conf_history: List of past confidence values [c_{t-k}, ..., c_{t-1}, c_t]
        bonus_weight: Base weight for bonus calculation
        min_matches: Minimum consecutive increases needed
        max_bonus: Maximum bonus cap
        trend_weight: Weight for trend component

    Returns:
        bonus: The computed bonus value
        trend_info: Dict with intermediate values for visualization
    """
    if len(conf_history) < 2:
        return 0.0, {'trend': 0, 'matches': 0, 'raw_bonus': 0}

    # Count consecutive increases
    matches = 0
    for i in range(1, len(conf_history)):
        if conf_history[i] > conf_history[i-1]:
            matches += 1
        else:
            matches = 0  # Reset on decrease

    # Calculate trend (average increase rate)
    if len(conf_history) >= 2:
        # Use recent differences
        diffs = [conf_history[i] - conf_history[i-1] for i in range(1, len(conf_history))]
        trend = np.mean(diffs) if diffs else 0
    else:
        trend = 0

    # Non-linear bonus calculation
    if matches >= min_matches:
        # Bonus = base_weight * matches * (1 + trend_weight * trend)
        raw_bonus = bonus_weight * matches * (1 + trend_weight * max(0, trend))
        bonus = min(raw_bonus, max_bonus)  # Cap at max_bonus
    else:
        bonus = 0.0
        raw_bonus = 0.0

    return bonus, {
        'trend': trend,
        'matches': matches,
        'raw_bonus': raw_bonus,
        'capped': raw_bonus > max_bonus
    }


def plot_trend_bonus_mechanism(save_path="exp_results/trend_bonus_illustration.pdf"):
    """
    Create a comprehensive illustration of the trend bonus mechanism.
    """
    fig = plt.figure(figsize=(14, 10))

    # Create grid for subplots
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    # ============== Panel A: Example Confidence Trajectories ==============
    ax1 = fig.add_subplot(gs[0, 0])

    steps = np.arange(10)

    # Three different trajectories
    # 1. Steady increase (gets bonus)
    conf_steady = 0.5 + 0.05 * steps + 0.01 * np.random.randn(10) * 0
    conf_steady = np.clip(conf_steady, 0, 1)

    # 2. Accelerating increase (gets larger bonus)
    conf_accel = 0.4 + 0.02 * steps + 0.005 * steps**1.5
    conf_accel = np.clip(conf_accel, 0, 1)

    # 3. Fluctuating (minimal bonus)
    conf_fluct = 0.6 + 0.1 * np.sin(steps * 0.8) + 0.02 * steps
    conf_fluct = np.clip(conf_fluct, 0, 1)

    ax1.plot(steps, conf_steady, 'o-', color='#2ecc71', linewidth=2, markersize=6, label='Steady ↑')
    ax1.plot(steps, conf_accel, 's-', color='#3498db', linewidth=2, markersize=6, label='Accelerating ↑')
    ax1.plot(steps, conf_fluct, '^-', color='#e74c3c', linewidth=2, markersize=6, label='Fluctuating')

    ax1.axhline(y=0.9, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Threshold')
    ax1.set_xlabel('Decoding Step $t$')
    ax1.set_ylabel('Confidence $c_t$')
    ax1.set_title('(a) Example Confidence Trajectories', fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.set_ylim(0.3, 1.0)
    ax1.grid(True, alpha=0.3)

    # ============== Panel B: Trend Calculation ==============
    ax2 = fig.add_subplot(gs[0, 1])

    # Show how trend is computed from history window
    window_size = 5
    history_example = [0.65, 0.70, 0.74, 0.79, 0.83]
    steps_hist = np.arange(len(history_example))

    ax2.plot(steps_hist, history_example, 'o-', color='#3498db', linewidth=2.5, markersize=10)

    # Annotate differences
    for i in range(1, len(history_example)):
        diff = history_example[i] - history_example[i-1]
        mid_y = (history_example[i] + history_example[i-1]) / 2
        ax2.annotate('', xy=(i, history_example[i]), xytext=(i-1, history_example[i-1]),
                    arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))
        ax2.text(i-0.5, mid_y + 0.02, f'+{diff:.2f}', ha='center', fontsize=9, color='#e74c3c')

    # Show trend calculation
    diffs = [history_example[i] - history_example[i-1] for i in range(1, len(history_example))]
    trend = np.mean(diffs)
    ax2.text(0.5, 0.95, f'Trend = mean(Δc) = {trend:.3f}', transform=ax2.transAxes,
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax2.set_xlabel('History Window')
    ax2.set_ylabel('Confidence')
    ax2.set_title('(b) Trend Calculation from History', fontweight='bold')
    ax2.set_xticks(steps_hist)
    ax2.set_xticklabels([f'$t-{4-i}$' for i in range(5)])
    ax2.set_ylim(0.6, 0.95)
    ax2.grid(True, alpha=0.3)

    # ============== Panel C: Non-linear Bonus Function ==============
    ax3 = fig.add_subplot(gs[0, 2])

    # Plot bonus as function of consecutive matches
    matches_range = np.arange(0, 8)
    bonus_weight = 0.02
    max_bonus = 0.08
    min_matches = 2

    # Different trend values
    trends = [0.0, 0.05, 0.10]
    colors = ['#95a5a6', '#3498db', '#2ecc71']

    for trend, color in zip(trends, colors):
        bonuses = []
        for m in matches_range:
            if m >= min_matches:
                raw = bonus_weight * m * (1 + 0.5 * trend)
                bonuses.append(min(raw, max_bonus))
            else:
                bonuses.append(0)
        ax3.plot(matches_range, bonuses, 'o-', color=color, linewidth=2, markersize=8,
                label=f'trend={trend:.2f}')

    ax3.axhline(y=max_bonus, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label=f'max={max_bonus}')
    ax3.axvline(x=min_matches, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)
    ax3.text(min_matches + 0.1, 0.01, f'min_matches={min_matches}', fontsize=9, color='gray')

    ax3.set_xlabel('Consecutive Increases (matches)')
    ax3.set_ylabel('Bonus')
    ax3.set_title('(c) Non-linear Bonus Function', fontweight='bold')
    ax3.legend(loc='lower right', fontsize=9)
    ax3.set_ylim(-0.005, 0.10)
    ax3.grid(True, alpha=0.3)

    # ============== Panel D: Bonus Effect Illustration ==============
    ax4 = fig.add_subplot(gs[1, 0])

    # Show raw confidence vs boosted confidence
    steps_effect = np.arange(15)
    raw_conf = 0.5 + 0.03 * steps_effect
    raw_conf = np.clip(raw_conf, 0, 0.95)

    # Compute bonus at each step
    boosted_conf = raw_conf.copy()
    for t in range(2, len(raw_conf)):
        history = list(raw_conf[:t+1])
        bonus, _ = compute_trend_bonus(history[-5:])  # Use last 5 steps
        boosted_conf[t] = min(raw_conf[t] + bonus, 1.0)

    ax4.plot(steps_effect, raw_conf, 'o--', color='#95a5a6', linewidth=2, markersize=6, label='Raw $c_t$')
    ax4.plot(steps_effect, boosted_conf, 's-', color='#2ecc71', linewidth=2, markersize=6, label='Boosted $c_t + b_t$')

    # Shade the bonus region
    ax4.fill_between(steps_effect, raw_conf, boosted_conf, alpha=0.3, color='#2ecc71', label='Bonus')

    ax4.axhline(y=0.9, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Threshold τ')

    # Find where boosted crosses threshold earlier
    raw_cross = np.where(raw_conf >= 0.9)[0]
    boosted_cross = np.where(boosted_conf >= 0.9)[0]

    if len(raw_cross) > 0 and len(boosted_cross) > 0:
        ax4.axvline(x=raw_cross[0], color='#95a5a6', linestyle=':', alpha=0.5)
        ax4.axvline(x=boosted_cross[0], color='#2ecc71', linestyle=':', alpha=0.5)
        ax4.annotate('', xy=(boosted_cross[0], 0.92), xytext=(raw_cross[0], 0.92),
                    arrowprops=dict(arrowstyle='<->', color='purple', lw=2))
        ax4.text((raw_cross[0] + boosted_cross[0])/2, 0.94, 'Earlier!', ha='center',
                fontsize=10, color='purple', fontweight='bold')

    ax4.set_xlabel('Decoding Step $t$')
    ax4.set_ylabel('Confidence')
    ax4.set_title('(d) Effect: Earlier Threshold Crossing', fontweight='bold')
    ax4.legend(loc='lower right', fontsize=9)
    ax4.set_ylim(0.4, 1.0)
    ax4.grid(True, alpha=0.3)

    # ============== Panel E: Bonus Accumulation Over Steps ==============
    ax5 = fig.add_subplot(gs[1, 1])

    # Show bonus values over decoding steps
    bonus_values = []
    for t in range(len(raw_conf)):
        if t < 2:
            bonus_values.append(0)
        else:
            history = list(raw_conf[:t+1])
            bonus, info = compute_trend_bonus(history[-5:])
            bonus_values.append(bonus)

    ax5.bar(steps_effect, bonus_values, color='#2ecc71', alpha=0.7, edgecolor='#27ae60', linewidth=1.5)
    ax5.axhline(y=0.08, color='red', linestyle='--', linewidth=1.5, label='max_bonus')

    ax5.set_xlabel('Decoding Step $t$')
    ax5.set_ylabel('Bonus $b_t$')
    ax5.set_title('(e) Bonus Values Over Steps', fontweight='bold')
    ax5.legend(loc='upper left', fontsize=9)
    ax5.set_ylim(0, 0.10)
    ax5.grid(True, alpha=0.3, axis='y')

    # ============== Panel F: Formula Summary ==============
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    # Create text box with formulas
    formula_text = """
    Trend-Aware Bonus Mechanism
    ══════════════════════════════════════

    1. Compute trend from history:
       $\\mathrm{trend} = \\frac{1}{k}\\sum_{i=1}^{k}(c_{t-i+1} - c_{t-i})$

    2. Count consecutive increases:
       $m = $ # of consecutive steps where $c_t > c_{t-1}$

    3. Compute bonus (non-linear):
       $b_t = \\begin{cases}
       \\min(\\omega \\cdot m \\cdot (1 + \\lambda \\cdot \\mathrm{trend}),\\, b_{max}) & m \\geq m_{min} \\\\
       0 & m < m_{min}
       \\end{cases}$

    4. Apply bonus to confidence:
       $\\tilde{c}_t = c_t + b_t$

    5. Decode if boosted confidence exceeds threshold:
       Decode position $i$ if $\\tilde{c}_t^{(i)} \\geq \\tau$

    ══════════════════════════════════════
    Parameters: $\\omega=0.02$, $\\lambda=0.5$, $m_{min}=2$, $b_{max}=0.08$
    """

    ax6.text(0.05, 0.95, formula_text, transform=ax6.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6', linewidth=2))

    ax6.set_title('(f) Formula Summary', fontweight='bold', y=1.0)

    plt.suptitle('Trend-Aware Bonus Mechanism Illustration', fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_simple_trend_illustration(save_path="exp_results/trend_bonus_simple.pdf"):
    """
    Create a simpler, cleaner illustration focusing on the key concept.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # ============== Panel A: Confidence History & Trend ==============
    ax1 = axes[0]

    steps = np.arange(8)
    conf = [0.55, 0.62, 0.68, 0.75, 0.81, 0.85, 0.88, 0.91]

    ax1.plot(steps, conf, 'o-', color='#3498db', linewidth=2.5, markersize=10, label='Confidence')

    # Highlight trend
    for i in range(1, len(conf)):
        ax1.annotate('', xy=(i, conf[i]), xytext=(i-1, conf[i-1]),
                    arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2,
                                   connectionstyle='arc3,rad=0.1'))

    ax1.axhline(y=0.9, color='gray', linestyle='--', linewidth=2, label='Threshold τ=0.9')

    # Add trend annotation
    ax1.annotate('Positive Trend\n(7 consecutive ↑)', xy=(4, 0.78), fontsize=11,
                ha='center', color='#e74c3c', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax1.set_xlabel('Decoding Step', fontsize=12)
    ax1.set_ylabel('Confidence', fontsize=12)
    ax1.set_title('(a) Confidence with Positive Trend', fontweight='bold', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.set_ylim(0.5, 1.0)
    ax1.grid(True, alpha=0.3)

    # ============== Panel B: Non-linear Bonus Function ==============
    ax2 = axes[1]

    matches = np.arange(0, 10)

    # Bonus function
    def bonus_func(m, trend=0.05):
        if m < 2:
            return 0
        raw = 0.02 * m * (1 + 0.5 * trend)
        return min(raw, 0.08)

    bonuses = [bonus_func(m) for m in matches]

    colors = ['#e74c3c' if m < 2 else '#2ecc71' for m in matches]
    bars = ax2.bar(matches, bonuses, color=colors, alpha=0.7, edgecolor='black', linewidth=1)

    ax2.axhline(y=0.08, color='red', linestyle='--', linewidth=2, label='$b_{max}=0.08$')
    ax2.axvline(x=1.5, color='gray', linestyle=':', linewidth=2)

    # Annotations
    ax2.text(0.5, 0.085, 'No bonus\n(m < 2)', ha='center', fontsize=10, color='#e74c3c')
    ax2.text(5, 0.085, 'Capped at $b_{max}$', ha='center', fontsize=10, color='red')

    ax2.set_xlabel('Consecutive Increases (m)', fontsize=12)
    ax2.set_ylabel('Bonus', fontsize=12)
    ax2.set_title('(b) Non-linear Bonus Function', fontweight='bold', fontsize=12)
    ax2.legend(loc='upper left')
    ax2.set_ylim(0, 0.10)
    ax2.grid(True, alpha=0.3, axis='y')

    # ============== Panel C: Effect on Decoding ==============
    ax3 = axes[2]

    steps = np.arange(12)
    raw_conf = 0.5 + 0.035 * steps
    raw_conf = np.clip(raw_conf, 0, 0.95)

    # Compute boosted confidence
    boosted_conf = raw_conf.copy()
    for t in range(len(raw_conf)):
        if t >= 2:
            # Simplified: assume consistent positive trend
            matches = t
            bonus = min(0.02 * min(matches, 4) * 1.025, 0.08)
            boosted_conf[t] = min(raw_conf[t] + bonus, 1.0)

    ax3.plot(steps, raw_conf, 'o--', color='#95a5a6', linewidth=2, markersize=8, label='Raw confidence')
    ax3.plot(steps, boosted_conf, 's-', color='#2ecc71', linewidth=2.5, markersize=8, label='With trend bonus')
    ax3.fill_between(steps, raw_conf, boosted_conf, alpha=0.3, color='#2ecc71')

    ax3.axhline(y=0.9, color='red', linestyle='--', linewidth=2, label='Threshold τ')

    # Find crossing points
    raw_cross_idx = np.argmax(raw_conf >= 0.9)
    boosted_cross_idx = np.argmax(boosted_conf >= 0.9)

    if raw_cross_idx > 0 and boosted_cross_idx > 0:
        ax3.scatter([raw_cross_idx], [0.9], color='#95a5a6', s=150, zorder=5, marker='*')
        ax3.scatter([boosted_cross_idx], [0.9], color='#2ecc71', s=150, zorder=5, marker='*')

        # Arrow showing speedup
        ax3.annotate('', xy=(boosted_cross_idx, 0.85), xytext=(raw_cross_idx, 0.85),
                    arrowprops=dict(arrowstyle='<->', color='purple', lw=2.5))
        speedup = raw_cross_idx - boosted_cross_idx
        ax3.text((raw_cross_idx + boosted_cross_idx)/2, 0.82, f'{speedup} steps\nearlier!',
                ha='center', fontsize=11, color='purple', fontweight='bold')

    ax3.set_xlabel('Decoding Step', fontsize=12)
    ax3.set_ylabel('Confidence', fontsize=12)
    ax3.set_title('(c) Earlier Decoding with Bonus', fontweight='bold', fontsize=12)
    ax3.legend(loc='lower right')
    ax3.set_ylim(0.4, 1.0)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    # Generate both versions
    plot_trend_bonus_mechanism("exp_results/trend_bonus_illustration.pdf")
    plot_simple_trend_illustration("exp_results/trend_bonus_simple.pdf")

    print("\nGenerated illustrations:")
    print("1. exp_results/trend_bonus_illustration.pdf - Comprehensive 6-panel figure")
    print("2. exp_results/trend_bonus_simple.pdf - Simple 3-panel figure")
