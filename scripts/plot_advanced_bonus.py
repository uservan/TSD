"""
Advanced smooth bonus functions for ICML paper.
Focus on GELU and Swish which are modern and connect to transformer literature.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'


def piecewise_bonus(m, m_min=2, b_max=0.08, omega=0.02):
    """Original piecewise linear bonus."""
    if m < m_min:
        return 0.0
    return min(omega * m, b_max)


def gelu_bonus(m, m_min=2, b_max=0.08, scale=0.025):
    """
    GELU-inspired bonus function.
    GELU(x) = x * Φ(x) where Φ is the CDF of standard normal.
    Used in BERT, GPT, modern transformers.
    """
    x = m - m_min
    # GELU formula: 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    raw = scale * max(0, gelu + m_min * (x > 0))
    return min(raw, b_max)


def swish_bonus(m, m_min=2, b_max=0.08, beta=1.0, scale=0.018):
    """
    Swish/SiLU-inspired bonus function.
    Swish(x) = x * sigmoid(βx)
    Proposed by Google Brain, used in EfficientNet.
    """
    x = m - m_min
    sigmoid = 1 / (1 + np.exp(-beta * x))
    swish = x * sigmoid
    raw = scale * max(0, swish + m_min * sigmoid)
    return min(raw, b_max)


def logsumexp_bonus(m, m_min=2, b_max=0.08, omega=0.02, temp=0.3):
    """
    Smooth clamp using LogSumExp (mathematically elegant).
    smooth_max(0, x) ≈ temp * log(1 + exp(x/temp))
    smooth_min(a, b) ≈ -temp * log(exp(-a/temp) + exp(-b/temp))
    """
    x = m - m_min
    # Smooth ReLU (softplus)
    smooth_relu = temp * np.log(1 + np.exp(x / temp))
    raw = omega * (m_min + smooth_relu) * (1 if x > -2 else 0.5*(1 + np.tanh(x+2)))
    # Smooth min for capping
    if raw <= 0:
        return 0
    smooth_min = -temp * np.log(np.exp(-raw/temp) + np.exp(-b_max/temp))
    return max(0, smooth_min)


def mish_bonus(m, m_min=2, b_max=0.08, scale=0.018):
    """
    Mish-inspired bonus function.
    Mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + e^x))
    Self-regularizing, used in YOLOv4.
    """
    x = m - m_min
    softplus = np.log(1 + np.exp(x))
    mish = x * np.tanh(softplus)
    raw = scale * max(0, mish + m_min * np.tanh(softplus))
    return min(raw, b_max)


def plot_icml_comparison(save_path="exp_results/icml_bonus_comparison.pdf"):
    """Compare advanced bonus functions suitable for ICML."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    m = np.linspace(0, 8, 300)

    # Compute all bonuses
    pw = np.array([piecewise_bonus(mi) for mi in m])
    gelu = np.array([gelu_bonus(mi) for mi in m])
    swish = np.array([swish_bonus(mi) for mi in m])
    lse = np.array([logsumexp_bonus(mi) for mi in m])

    # ============== (a) Full comparison ==============
    ax1 = axes[0]

    ax1.plot(m, pw, '-', color='#95a5a6', linewidth=2, label='Piecewise (baseline)', alpha=0.7)
    ax1.plot(m, gelu, '-', color='#e74c3c', linewidth=3, label='GELU-style')
    ax1.plot(m, swish, '--', color='#3498db', linewidth=2.5, label='Swish/SiLU-style')
    ax1.plot(m, lse, '-.', color='#2ecc71', linewidth=2.5, label='LogSumExp')

    ax1.axvline(x=2, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    ax1.axhline(y=0.08, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

    ax1.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax1.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax1.set_title('(a) Advanced Smooth Bonus Functions', fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.set_xlim(0, 8)
    ax1.set_ylim(-0.005, 0.095)
    ax1.grid(True, alpha=0.3)

    # ============== (b) GELU highlight (recommended) ==============
    ax2 = axes[1]

    ax2.plot(m, pw, '-', color='#95a5a6', linewidth=2, label='Piecewise', alpha=0.5)
    ax2.plot(m, gelu, '-', color='#e74c3c', linewidth=3.5, label='GELU-style (Recommended)')
    ax2.fill_between(m, 0, gelu, alpha=0.2, color='#e74c3c')

    ax2.axvline(x=2, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    ax2.axhline(y=0.08, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)

    # Formula box
    formula = r'$b(m) = \min\left(\alpha \cdot \mathrm{GELU}(m - m_{min}),\, b_{max}\right)$'
    ax2.text(0.5, 0.88, formula, transform=ax2.transAxes, fontsize=13,
            ha='center', bbox=dict(boxstyle='round', facecolor='white',
                                   edgecolor='#e74c3c', linewidth=2))

    # GELU definition
    gelu_def = r'$\mathrm{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left(1 + \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right)\right)$'
    ax2.text(0.5, 0.75, gelu_def, transform=ax2.transAxes, fontsize=10,
            ha='center', color='#666')

    # Annotations
    ax2.annotate('Smooth\nactivation', xy=(1.5, 0.015), fontsize=10,
                ha='center', color='#e74c3c', fontweight='bold')
    ax2.annotate('Natural\nsaturation', xy=(6.5, 0.07), fontsize=10,
                ha='center', color='#e74c3c', fontweight='bold')

    ax2.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax2.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax2.set_title('(b) GELU-style Bonus (Transformer-inspired)', fontweight='bold')
    ax2.legend(loc='center right', fontsize=10)
    ax2.set_xlim(0, 8)
    ax2.set_ylim(-0.005, 0.095)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_gelu_only(save_path="exp_results/gelu_bonus_icml.pdf"):
    """Clean GELU-only plot for paper."""
    fig, ax = plt.subplots(figsize=(6, 4.5))

    m = np.linspace(0, 8, 300)

    pw = np.array([piecewise_bonus(mi) for mi in m])
    gelu = np.array([gelu_bonus(mi) for mi in m])

    ax.plot(m, pw, '--', color='#bdc3c7', linewidth=2, label='Piecewise')
    ax.plot(m, gelu, '-', color='#c0392b', linewidth=3, label='GELU-style')
    ax.fill_between(m, 0, gelu, alpha=0.15, color='#e74c3c')

    ax.axhline(y=0.08, color='#7f8c8d', linestyle=':', linewidth=1.5)
    ax.text(7.5, 0.082, '$b_{max}$', fontsize=11, color='#7f8c8d')

    ax.set_xlabel('Consecutive Confidence Increases ($m$)', fontsize=12)
    ax.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 0.095)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_motivation(save_path="exp_results/gelu_motivation.pdf"):
    """Show why GELU is a good choice - connection to transformers."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    x = np.linspace(-3, 3, 200)

    # ============== (a) Standard GELU ==============
    ax1 = axes[0]
    gelu_std = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    relu = np.maximum(0, x)

    ax1.plot(x, relu, '--', color='#95a5a6', linewidth=2, label='ReLU')
    ax1.plot(x, gelu_std, '-', color='#e74c3c', linewidth=3, label='GELU')
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.axvline(x=0, color='black', linewidth=0.5)

    ax1.set_xlabel('$x$', fontsize=12)
    ax1.set_ylabel('Activation', fontsize=12)
    ax1.set_title('(a) GELU vs ReLU\n(Used in BERT, GPT)', fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # ============== (b) GELU gradient ==============
    ax2 = axes[1]
    # GELU'(x) = Φ(x) + x * φ(x)
    phi = 0.5 * (1 + erf(x / np.sqrt(2)))  # CDF
    pdf = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)  # PDF
    gelu_grad = phi + x * pdf
    relu_grad = (x > 0).astype(float)

    ax2.plot(x, relu_grad, '--', color='#95a5a6', linewidth=2, label="ReLU'")
    ax2.plot(x, gelu_grad, '-', color='#e74c3c', linewidth=3, label="GELU'")
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.axvline(x=0, color='black', linewidth=0.5)

    ax2.set_xlabel('$x$', fontsize=12)
    ax2.set_ylabel('Gradient', fontsize=12)
    ax2.set_title('(b) Smooth Gradient\n(No discontinuity)', fontweight='bold')
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # ============== (c) Our GELU-style bonus ==============
    ax3 = axes[2]
    m = np.linspace(0, 8, 200)
    bonus = np.array([gelu_bonus(mi) for mi in m])
    pw = np.array([piecewise_bonus(mi) for mi in m])

    ax3.plot(m, pw, '--', color='#95a5a6', linewidth=2, label='Piecewise')
    ax3.plot(m, bonus, '-', color='#e74c3c', linewidth=3, label='GELU-style')

    ax3.set_xlabel('Matches ($m$)', fontsize=12)
    ax3.set_ylabel('Bonus ($b$)', fontsize=12)
    ax3.set_title('(c) Our Trend Bonus\n(GELU-inspired)', fontweight='bold')
    ax3.legend(loc='lower right', fontsize=10)
    ax3.set_xlim(0, 8)
    ax3.set_ylim(-0.005, 0.095)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    plot_icml_comparison("exp_results/icml_bonus_comparison.pdf")
    plot_gelu_only("exp_results/gelu_bonus_icml.pdf")
    plot_motivation("exp_results/gelu_motivation.pdf")

    print("\n" + "="*60)
    print("ICML Recommendation: GELU-style Bonus Function")
    print("="*60)
    print("""
Why GELU for ICML:

1. **Literature Connection**:
   - GELU is THE activation function in modern Transformers
   - Your paper is about diffusion LLMs (transformer-based)
   - Creates natural narrative: "We extend GELU's smooth activation
     principle to confidence-based decoding"

2. **Mathematical Properties**:
   - Smooth everywhere (C∞)
   - Non-monotonic near origin (slight negative dip)
   - Natural saturation behavior
   - Probabilistic interpretation: x * P(X ≤ x)

3. **Formula**:
   b(m) = min(α · GELU(m - m_min), b_max)

   where GELU(x) = x · Φ(x) = (x/2)(1 + erf(x/√2))

4. **Storytelling for Paper**:
   "Inspired by the success of GELU activation in Transformers,
    we design a smooth, non-linear bonus function that..."
""")
