"""
Plot convergence behavior of representative tokens at different positions.
Illustrates how confidence evolves over decoding steps for specific tokens.
Supports comparison across multiple methods (ours, threshold, fixed_step).
"""
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12


def plot_method_comparison(data_paths, method_names, positions, save_path, title="Token Convergence Comparison"):
    """
    Plot token convergence comparing multiple methods side by side.

    Args:
        data_paths: Dict of {method_name: data_path}
        method_names: List of method display names
        positions: List of token positions to plot
        save_path: Path to save the figure
        title: Plot title
    """
    n_positions = len(positions)
    n_methods = len(data_paths)

    fig, axes = plt.subplots(n_positions, n_methods, figsize=(4*n_methods, 3.5*n_positions),
                              squeeze=False, sharey=True)

    # Colors for methods
    method_colors = {
        'fixed_step': '#e74c3c',   # Red
        'threshold': '#3498db',     # Blue
        'ours': '#2ecc71'           # Green
    }

    method_display = {
        'fixed_step': 'Fixed-Step',
        'threshold': 'Threshold',
        'ours': 'Ours'
    }

    for col, (method_key, data_path) in enumerate(data_paths.items()):
        # Load data
        data = np.load(data_path)
        mean_conf_map = data['mean_conf_map']
        num_steps, num_positions = mean_conf_map.shape

        # Find actual steps
        actual_steps = num_steps
        for step in range(num_steps):
            if np.all(mean_conf_map[step, :] >= 0.999):
                actual_steps = step + 1
                break

        steps = np.arange(actual_steps)
        color = method_colors.get(method_key, '#333333')

        for row, pos in enumerate(positions):
            ax = axes[row, col]

            if pos >= num_positions:
                continue

            conf_values = mean_conf_map[:actual_steps, pos]

            # Find decoded step
            decoded_step = actual_steps
            for s in range(actual_steps):
                if conf_values[s] >= 0.999:
                    decoded_step = s
                    break

            # Fill area under curve
            ax.fill_between(steps, 0.2, conf_values, alpha=0.3, color=color)
            ax.plot(steps, conf_values, color=color, linewidth=2.5)

            # Threshold line
            ax.axhline(y=0.9, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

            # Mark decoded point
            if decoded_step < actual_steps:
                ax.axvline(x=decoded_step, color=color, linestyle='--', alpha=0.5)
                ax.scatter([decoded_step], [1.0], color=color, marker='*', s=200,
                           edgecolors='black', linewidths=1.5, zorder=10)

            # Labels
            if row == n_positions - 1:
                ax.set_xlabel('Decoding Step', fontsize=11)
            if col == 0:
                ax.set_ylabel('Confidence', fontsize=11)

            # Title for top row
            if row == 0:
                ax.set_title(f'{method_display.get(method_key, method_key)}', fontsize=13, fontweight='bold')

            # Position label on right side
            if col == n_methods - 1:
                ax.text(1.02, 0.5, f'$x_{{{pos}}}$', transform=ax.transAxes,
                        fontsize=12, va='center', fontweight='bold')

            # Add decoded step annotation
            ax.text(0.95, 0.05, f'step={decoded_step}', transform=ax.transAxes,
                    fontsize=9, ha='right', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            ax.set_xlim(0, max(actual_steps - 1, 1))
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_single_position_comparison(data_paths, position, save_path, title="Token Convergence Comparison"):
    """
    Plot convergence for a single position comparing all methods in one subplot.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    method_colors = {
        'fixed_step': '#e74c3c',
        'threshold': '#3498db',
        'ours': '#2ecc71'
    }

    method_display = {
        'fixed_step': 'Fixed-Step (Baseline)',
        'threshold': 'Threshold (Baseline)',
        'ours': 'Ours (TST)'
    }

    linestyles = {
        'fixed_step': '-',
        'threshold': '--',
        'ours': '-'
    }

    for method_key, data_path in data_paths.items():
        data = np.load(data_path)
        mean_conf_map = data['mean_conf_map']
        num_steps, num_positions = mean_conf_map.shape

        # Find actual steps
        actual_steps = num_steps
        for step in range(num_steps):
            if np.all(mean_conf_map[step, :] >= 0.999):
                actual_steps = step + 1
                break

        if position >= num_positions:
            continue

        conf_values = mean_conf_map[:actual_steps, position]
        steps = np.arange(actual_steps)

        # Find decoded step
        decoded_step = actual_steps
        for s in range(actual_steps):
            if conf_values[s] >= 0.999:
                decoded_step = s
                break

        color = method_colors.get(method_key, '#333333')
        ls = linestyles.get(method_key, '-')
        label = f"{method_display.get(method_key, method_key)} (step={decoded_step})"

        ax.plot(steps, conf_values, color=color, linewidth=2.5, linestyle=ls, label=label)

        # Mark decoded point
        if decoded_step < actual_steps:
            ax.scatter([decoded_step], [1.0], color=color, marker='*', s=200,
                       edgecolors='black', linewidths=1.5, zorder=10)

    ax.axhline(y=0.9, color='gray', linestyle=':', linewidth=2, alpha=0.7, label='Threshold (0.9)')

    ax.set_xlabel('Decoding Step', fontsize=14)
    ax.set_ylabel('Confidence', fontsize=14)
    ax.set_title(f'{title} (Position $x_{{{position}}}$)', fontsize=16, fontweight='bold')
    ax.set_ylim(0.2, 1.05)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


def plot_all_methods_all_positions(data_paths, positions, save_path, title="Token Convergence"):
    """
    Plot all methods for each position in separate subplots (1 row per position).
    """
    n_positions = len(positions)
    fig, axes = plt.subplots(1, n_positions, figsize=(4*n_positions, 4), sharey=True)
    if n_positions == 1:
        axes = [axes]

    method_colors = {
        'fixed_step': '#E8928C',   # Deeper red for baseline
        'threshold': '#AFD8E4',     # Light blue for baseline
        'ours': '#8FC093'           # Deeper green for ours
    }

    method_display = {
        'fixed_step': 'Baseline',
        'threshold': 'Threshold',
        'ours': 'Ours'
    }

    # All solid lines
    linestyles = {
        'fixed_step': '-',
        'threshold': '-',
        'ours': '-'
    }

    linewidths = {
        'fixed_step': 2.5,
        'threshold': 2.5,
        'ours': 2.5
    }

    for i, (ax, pos) in enumerate(zip(axes, positions)):
        decoded_steps = {}
        threshold_cross_steps = {}  # Track when confidence first crosses 0.9
        max_steps_for_plot = 0  # Track max steps across methods for x-axis

        for method_key, data_path in data_paths.items():
            data = np.load(data_path)
            mean_conf_map = data['mean_conf_map']
            num_steps, num_positions = mean_conf_map.shape

            # Find actual steps
            actual_steps = num_steps
            for step in range(num_steps):
                if np.all(mean_conf_map[step, :] >= 0.999):
                    actual_steps = step + 1
                    break

            if pos >= num_positions:
                continue

            conf_values = mean_conf_map[:actual_steps, pos]
            steps = np.arange(actual_steps)

            # Find decoded step (when confidence reaches 1.0)
            decoded_step = actual_steps
            for s in range(actual_steps):
                if conf_values[s] >= 0.999:
                    decoded_step = s
                    break

            # Find when confidence first crosses threshold 0.9
            threshold_step = None
            for s in range(actual_steps):
                if conf_values[s] >= 0.9:
                    threshold_step = s
                    break

            decoded_steps[method_key] = decoded_step
            threshold_cross_steps[method_key] = threshold_step
            max_steps_for_plot = max(max_steps_for_plot, actual_steps)

            color = method_colors.get(method_key, '#333333')
            ls = linestyles.get(method_key, '-')
            lw = linewidths.get(method_key, 2.5)

            # Fill area under curve with color
            ax.fill_between(steps, 0, conf_values, color=color, alpha=0.4)
            ax.plot(steps, conf_values, color=color, linewidth=lw, linestyle=ls,
                    label=method_display.get(method_key, method_key))

            # Mark threshold crossing point with star at y=0.9 line
            if threshold_step is not None and threshold_step < actual_steps:
                # Interpolate to find exact x position where curve crosses 0.9
                if threshold_step > 0 and conf_values[threshold_step - 1] < 0.9:
                    # Linear interpolation between previous and current step
                    x0, y0 = threshold_step - 1, conf_values[threshold_step - 1]
                    x1, y1 = threshold_step, conf_values[threshold_step]
                    exact_x = x0 + (0.9 - y0) / (y1 - y0) * (x1 - x0)
                else:
                    exact_x = threshold_step
                ax.scatter([exact_x], [0.9], color=color,
                           marker='*', s=200, edgecolors='black', linewidths=1, zorder=10)

        ax.axhline(y=0.9, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)

        ax.set_xlabel('Decoding Step', fontsize=12)
        if i == 0:
            ax.set_ylabel('Confidence', fontsize=12)

        ax.set_title(f'Position $x_{{{pos}}}$', fontsize=11)

        ax.set_xlim(0, max_steps_for_plot - 1)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

        if i == n_positions - 1:
            ax.legend(loc='lower right', fontsize=13)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot token convergence curves")
    parser.add_argument("--ours_path", type=str, help="Path to ours method .npz file")
    parser.add_argument("--threshold_path", type=str, help="Path to threshold method .npz file")
    parser.add_argument("--fixed_path", type=str, help="Path to fixed_step method .npz file")
    parser.add_argument("--positions", type=str, default="32,96,160,224",
                        help="Comma-separated token positions")
    parser.add_argument("--save_dir", type=str, default="exp_results")
    parser.add_argument("--title", type=str, default="Token Convergence Behavior")
    parser.add_argument("--style", type=str, default="combined",
                        choices=["grid", "combined", "single"],
                        help="'grid' for method x position grid, 'combined' for all methods per position, 'single' for one position all methods")
    parser.add_argument("--single_pos", type=int, default=96,
                        help="Position for single mode")

    args = parser.parse_args()

    positions = [int(p.strip()) for p in args.positions.split(",")]
    os.makedirs(args.save_dir, exist_ok=True)

    # Build data paths dict
    data_paths = {}
    if args.ours_path:
        data_paths['ours'] = args.ours_path
    if args.threshold_path:
        data_paths['threshold'] = args.threshold_path
    if args.fixed_path:
        data_paths['fixed_step'] = args.fixed_path

    if len(data_paths) == 0:
        print("Error: Please provide at least one data path")
        exit(1)

    if args.style == "grid":
        save_path = os.path.join(args.save_dir, "token_convergence_grid.pdf")
        plot_method_comparison(data_paths, list(data_paths.keys()), positions, save_path, args.title)
    elif args.style == "combined":
        save_path = os.path.join(args.save_dir, "token_convergence_combined.pdf")
        plot_all_methods_all_positions(data_paths, positions, save_path, args.title)
    elif args.style == "single":
        save_path = os.path.join(args.save_dir, f"token_convergence_pos{args.single_pos}.pdf")
        plot_single_position_comparison(data_paths, args.single_pos, save_path, args.title)
