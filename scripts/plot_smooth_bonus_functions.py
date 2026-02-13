"""
Compare piecewise linear bonus with smooth approximations.
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'


def piecewise_bonus(m, m_min=2, b_max=0.08, omega=0.02):
    """Original piecewise linear bonus."""
    if m < m_min:
        return 0.0
    return min(omega * m, b_max)


def sigmoid_bonus(m, m_min=2, b_max=0.08, k=2.0):
    """Sigmoid-based smooth bonus."""
    # Shifted sigmoid, scaled to [0, b_max]
    return b_max / (1 + np.exp(-k * (m - m_min - 1)))


def softplus_bonus(m, m_min=2, b_max=0.08, beta=1.5):
    """Softplus-based smooth bonus (smooth ReLU)."""
    # softplus(x) = (1/beta) * log(1 + exp(beta * x))
    x = m - m_min
    raw = (1/beta) * np.log(1 + np.exp(beta * x)) * 0.02
    return min(raw, b_max)


def tanh_bonus(m, m_min=2, b_max=0.08, k=0.8):
    """Tanh-based smooth bonus."""
    x = m - m_min
    if x < 0:
        return b_max * 0.5 * (1 + np.tanh(k * x))  # Smooth transition near 0
    return b_max * np.tanh(k * x)


def smooth_clamp_bonus(m, m_min=2, b_max=0.08, omega=0.02, temp=0.5):
    """Smooth clamp using LogSumExp (smooth min)."""
    # Smooth ReLU for activation
    x = m - m_min
    smooth_relu = temp * np.log(1 + np.exp(x / temp))
    raw = omega * (m_min + smooth_relu)
    # Smooth min for capping
    smooth_min = -temp * np.log(np.exp(-raw/temp) + np.exp(-b_max/temp))
    return max(0, smooth_min)


def gelu_style_bonus(m, m_min=2, b_max=0.08, omega=0.02):
    """GELU-inspired smooth bonus."""
    x = m - m_min
    # GELU: x * Phi(x) where Phi is CDF of standard normal
    from scipy.special import erf
    gelu = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    raw = omega * (m_min + max(0, gelu))
    return min(raw, b_max)


def plot_comparison(save_path="exp_results/smooth_bonus_comparison.pdf"):
    """Compare all bonus functions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    m = np.linspace(0, 8, 200)

    # ============== (a) All functions comparison ==============
    ax1 = axes[0]

    # Compute all bonuses
    pw = np.array([piecewise_bonus(mi) for mi in m])
    sig = np.array([sigmoid_bonus(mi) for mi in m])
    sp = np.array([softplus_bonus(mi) for mi in m])
    th = np.array([tanh_bonus(mi) for mi in m])

    ax1.plot(m, pw, '-', color='#2ecc71', linewidth=3, label='Piecewise (original)')
    ax1.plot(m, sig, '--', color='#3498db', linewidth=2, label='Sigmoid')
    ax1.plot(m, sp, '-.', color='#e74c3c', linewidth=2, label='Softplus')
    ax1.plot(m, th, ':', color='#9b59b6', linewidth=2.5, label='Tanh')

    ax1.axvline(x=2, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax1.axhline(y=0.08, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    ax1.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax1.set_ylabel('Bonus ($b$)', fontsize=12)
    ax1.set_title('(a) Comparison of Bonus Functions', fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.set_xlim(0, 8)
    ax1.set_ylim(-0.005, 0.095)
    ax1.grid(True, alpha=0.3)

    # ============== (b) Zoomed view near transition ==============
    ax2 = axes[1]

    m_zoom = np.linspace(0, 4, 200)

    pw_z = np.array([piecewise_bonus(mi) for mi in m_zoom])
    sig_z = np.array([sigmoid_bonus(mi) for mi in m_zoom])
    sp_z = np.array([softplus_bonus(mi) for mi in m_zoom])
    th_z = np.array([tanh_bonus(mi) for mi in m_zoom])

    ax2.plot(m_zoom, pw_z, '-', color='#2ecc71', linewidth=3, label='Piecewise')
    ax2.plot(m_zoom, sig_z, '--', color='#3498db', linewidth=2, label='Sigmoid')
    ax2.plot(m_zoom, sp_z, '-.', color='#e74c3c', linewidth=2, label='Softplus')
    ax2.plot(m_zoom, th_z, ':', color='#9b59b6', linewidth=2.5, label='Tanh')

    ax2.axvline(x=2, color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='$m_{min}$')

    # Highlight the smooth transition region
    ax2.axvspan(1, 3, alpha=0.1, color='yellow')
    ax2.text(2, 0.055, 'Smooth\nTransition', ha='center', fontsize=10, style='italic')

    ax2.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax2.set_ylabel('Bonus ($b$)', fontsize=12)
    ax2.set_title('(b) Zoomed: Transition Region', fontweight='bold')
    ax2.legend(loc='lower right', fontsize=9)
    ax2.set_xlim(0, 4)
    ax2.set_ylim(-0.005, 0.065)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_formulas(save_path="exp_results/smooth_bonus_formulas.pdf"):
    """Show functions with their formulas."""
    fig, ax = plt.subplots(figsize=(10, 6))

    m = np.linspace(0, 8, 200)

    # Compute bonuses
    pw = np.array([piecewise_bonus(mi) for mi in m])
    sig = np.array([sigmoid_bonus(mi, k=1.5) for mi in m])
    sp = np.array([softplus_bonus(mi, beta=2.0) for mi in m])

    ax.plot(m, pw, '-', color='#2ecc71', linewidth=3, label='Piecewise')
    ax.plot(m, sig, '--', color='#3498db', linewidth=2.5, label='Sigmoid')
    ax.plot(m, sp, '-.', color='#e74c3c', linewidth=2.5, label='Softplus')

    ax.axvline(x=2, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
    ax.axhline(y=0.08, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

    # Formula annotations
    formulas = [
        ('Piecewise:', r'$b = \min(\omega m, b_{max}) \cdot \mathbf{1}_{m \geq m_{min}}$', '#2ecc71', (6, 0.045)),
        ('Sigmoid:', r'$b = \frac{b_{max}}{1 + e^{-k(m - m_{min} - 1)}}$', '#3498db', (6, 0.065)),
        ('Softplus:', r'$b = \min\left(\frac{1}{\beta}\log(1+e^{\beta(m-m_{min})}), b_{max}\right)$', '#e74c3c', (6, 0.025)),
    ]

    for name, formula, color, pos in formulas:
        ax.annotate(f'{name}\n{formula}', xy=pos, fontsize=10, color=color,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor=color))

    ax.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax.set_ylabel('Bonus ($b$)', fontsize=12)
    ax.set_title('Smooth Approximations of Non-linear Bonus Function', fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.005, 0.095)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_single_smooth(save_path="exp_results/smooth_bonus_sigmoid.pdf"):
    """Plot just the sigmoid version as the recommended smooth alternative."""
    fig, ax = plt.subplots(figsize=(7, 5))

    m = np.linspace(0, 8, 200)

    # Piecewise vs Sigmoid
    pw = np.array([piecewise_bonus(mi) for mi in m])
    sig = np.array([sigmoid_bonus(mi, k=1.8) for mi in m])

    ax.plot(m, pw, '-', color='#95a5a6', linewidth=2, label='Piecewise (original)', alpha=0.7)
    ax.plot(m, sig, '-', color='#e74c3c', linewidth=3, label='Sigmoid (smooth)')

    ax.fill_between(m, pw, sig, alpha=0.2, color='#3498db')

    ax.axvline(x=2, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=0.08, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)

    # Formula
    ax.text(0.5, 0.85, r'$b(m) = \frac{b_{max}}{1 + e^{-k(m - m_{min} - 1)}}$',
           transform=ax.transAxes, fontsize=14,
           bbox=dict(boxstyle='round', facecolor='white', edgecolor='#e74c3c', linewidth=2))

    # Annotations
    ax.annotate('Smooth activation\n(no hard threshold)', xy=(1.5, 0.02), fontsize=10,
               ha='center', color='#e74c3c')
    ax.annotate('Natural saturation', xy=(6, 0.075), fontsize=10,
               ha='center', color='#e74c3c')

    ax.set_xlabel('Consecutive Increases ($m$)', fontsize=12)
    ax.set_ylabel('Trend Bonus ($b$)', fontsize=12)
    ax.set_title('Sigmoid: Smooth Non-linear Bonus Function', fontweight='bold')
    ax.legend(loc='center right', fontsize=10)
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.005, 0.095)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs("exp_results", exist_ok=True)

    plot_comparison("exp_results/smooth_bonus_comparison.pdf")
    plot_formulas("exp_results/smooth_bonus_formulas.pdf")
    plot_single_smooth("exp_results/smooth_bonus_sigmoid.pdf")

    print("\n" + "="*50)
    print("Smooth function alternatives:")
    print("="*50)
    print("""
1. Sigmoid (推荐):
   b = b_max / (1 + exp(-k(m - m_min - 1)))
   - 自然的S形曲线，两端平滑过渡
   - 参数k控制过渡的陡峭程度

2. Softplus:
   b = min((1/β)·log(1 + exp(β(m - m_min))), b_max)
   - 平滑版ReLU，保持线性增长区域
   - 需要额外的min操作来截断

3. Tanh:
   b = b_max · tanh(k(m - m_min))
   - 有界函数，自然饱和
   - 原点对称，可能需要调整

4. GELU-style:
   b = ω · GELU(m - m_min)
   - 类似Transformer中的激活函数
   - 更平滑的过渡
""")
