"""
Plot confidence trajectory for trend bonus motivation figure.
"""
import matplotlib.pyplot as plt
import numpy as np
import json

def plot_trend_trajectory():
    """
    Plot confidence trajectories for correct vs incorrect tokens.
    This is a template - you need to collect actual data from generation.
    """

    # 示例数据结构 (需要从实际生成中收集)
    # 假设我们有8个denoising steps
    steps = np.arange(8, 0, -1)  # Step 8 -> 1

    # 模拟数据 - 替换为实际收集的数据
    # 正确token: 置信度持续上升
    correct_token_1 = [0.15, 0.25, 0.38, 0.52, 0.68, 0.79, 0.88, 0.95]
    correct_token_2 = [0.12, 0.22, 0.35, 0.48, 0.62, 0.75, 0.85, 0.92]
    correct_token_3 = [0.18, 0.30, 0.42, 0.55, 0.70, 0.82, 0.90, 0.96]

    # 错误token: 置信度波动或下降
    wrong_token_1 = [0.20, 0.35, 0.28, 0.42, 0.38, 0.45, 0.40, 0.35]
    wrong_token_2 = [0.25, 0.40, 0.55, 0.45, 0.50, 0.42, 0.38, 0.30]
    wrong_token_3 = [0.30, 0.28, 0.32, 0.25, 0.30, 0.28, 0.25, 0.22]

    # 创建图
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # 绘制正确token轨迹 (绿色系)
    ax.plot(steps, correct_token_1, 'o-', color='#2ecc71', linewidth=2,
            markersize=6, label='Correct token 1')
    ax.plot(steps, correct_token_2, 's-', color='#27ae60', linewidth=2,
            markersize=6, label='Correct token 2')
    ax.plot(steps, correct_token_3, '^-', color='#1e8449', linewidth=2,
            markersize=6, label='Correct token 3')

    # 绘制错误token轨迹 (红色系)
    ax.plot(steps, wrong_token_1, 'o--', color='#e74c3c', linewidth=2,
            markersize=6, label='Incorrect token 1')
    ax.plot(steps, wrong_token_2, 's--', color='#c0392b', linewidth=2,
            markersize=6, label='Incorrect token 2')
    ax.plot(steps, wrong_token_3, '^--', color='#922b21', linewidth=2,
            markersize=6, label='Incorrect token 3')

    # 添加趋势区域标注
    ax.axhspan(0.8, 1.0, alpha=0.1, color='green', label='High confidence zone')
    ax.axhspan(0.0, 0.4, alpha=0.1, color='red', label='Low confidence zone')

    # 设置标签
    ax.set_xlabel('Denoising Step (T → 1)', fontsize=12)
    ax.set_ylabel('Prediction Confidence', fontsize=12)
    ax.set_title('Confidence Trajectory: Correct vs Incorrect Tokens', fontsize=14)

    # 设置坐标轴
    ax.set_xlim(8.5, 0.5)  # 反转x轴，从T到1
    ax.set_ylim(0, 1)
    ax.set_xticks(steps)

    # 添加图例
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10)

    # 添加网格
    ax.grid(True, linestyle='--', alpha=0.3)

    # 添加注释
    ax.annotate('Positive Trend\n(Converging)', xy=(3, 0.85), fontsize=10,
                color='green', ha='center')
    ax.annotate('Oscillating\n(Unstable)', xy=(3, 0.35), fontsize=10,
                color='red', ha='center')

    plt.tight_layout()
    plt.savefig('trend_trajectory.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('trend_trajectory.png', bbox_inches='tight', dpi=300)
    print("Saved: trend_trajectory.pdf / .png")
    plt.show()


def plot_trend_distribution():
    """
    Plot distribution of average trend for correct vs incorrect tokens.
    """
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    # 模拟数据 - 替换为实际数据
    np.random.seed(42)
    correct_trends = np.random.normal(0.08, 0.03, 200)  # 正趋势
    incorrect_trends = np.random.normal(-0.02, 0.05, 200)  # 负/波动趋势

    # 绘制直方图
    ax.hist(correct_trends, bins=30, alpha=0.7, color='#2ecc71',
            label='Correct tokens', density=True)
    ax.hist(incorrect_trends, bins=30, alpha=0.7, color='#e74c3c',
            label='Incorrect tokens', density=True)

    # 添加垂直线表示均值
    ax.axvline(correct_trends.mean(), color='#27ae60', linestyle='--',
               linewidth=2, label=f'Correct mean: {correct_trends.mean():.3f}')
    ax.axvline(incorrect_trends.mean(), color='#c0392b', linestyle='--',
               linewidth=2, label=f'Incorrect mean: {incorrect_trends.mean():.3f}')

    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

    ax.set_xlabel('Average Confidence Trend (Δp)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Distribution of Confidence Trends', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig('trend_distribution.pdf', bbox_inches='tight', dpi=300)
    plt.savefig('trend_distribution.png', bbox_inches='tight', dpi=300)
    print("Saved: trend_distribution.pdf / .png")
    plt.show()


if __name__ == "__main__":
    plot_trend_trajectory()
    plot_trend_distribution()
