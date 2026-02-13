"""
Case Study Analysis for Temporal and Spatial Consistency Motivation
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from transformers import AutoTokenizer, AutoModel
import json
import os

# Set up matplotlib for publication-quality figures
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10


class CaseStudyCollector:
    """Collect data for case study visualization during generation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.step_data = []  # List of dicts for each step
        self.final_tokens = None
        self.prompt_length = 0

    def log_step(self, step, confidence, predicted_tokens, is_masked):
        """Log data for one denoising step."""
        self.step_data.append({
            'step': step,
            'confidence': confidence.cpu().numpy().copy(),
            'predicted_tokens': predicted_tokens.cpu().numpy().copy(),
            'is_masked': is_masked.cpu().numpy().copy() if is_masked is not None else None,
        })

    def set_final(self, tokens, prompt_length):
        """Set the final generated tokens."""
        self.final_tokens = tokens.cpu().numpy().copy()
        self.prompt_length = prompt_length

    def analyze_temporal_consistency(self):
        """Analyze temporal consistency patterns."""
        if len(self.step_data) < 2:
            return None

        num_positions = len(self.step_data[0]['predicted_tokens'])
        num_steps = len(self.step_data)

        # Track consecutive count at each step
        consecutive_counts = np.zeros((num_steps, num_positions))
        confidence_history = np.zeros((num_steps, num_positions))
        token_history = np.zeros((num_steps, num_positions), dtype=int)

        for t, data in enumerate(self.step_data):
            confidence_history[t] = data['confidence']
            token_history[t] = data['predicted_tokens']

            if t == 0:
                consecutive_counts[t] = 1
            else:
                same_as_prev = (token_history[t] == token_history[t-1])
                consecutive_counts[t] = np.where(
                    same_as_prev,
                    consecutive_counts[t-1] + 1,
                    1
                )

        return {
            'consecutive_counts': consecutive_counts,
            'confidence_history': confidence_history,
            'token_history': token_history,
            'num_steps': num_steps,
            'num_positions': num_positions,
        }

    def analyze_spatial_consistency(self, kernel_size=5):
        """Analyze spatial consistency patterns."""
        if len(self.step_data) < 1:
            return None

        num_positions = len(self.step_data[0]['predicted_tokens'])
        num_steps = len(self.step_data)

        spatial_scores = np.zeros((num_steps, num_positions))
        confidence_history = np.zeros((num_steps, num_positions))

        half_k = kernel_size // 2

        for t, data in enumerate(self.step_data):
            conf = data['confidence']
            confidence_history[t] = conf

            # Compute spatial score for each position
            for i in range(num_positions):
                neighbors = []
                for j in range(max(0, i - half_k), min(num_positions, i + half_k + 1)):
                    if j != i:
                        neighbors.append(conf[j])
                if neighbors:
                    spatial_scores[t, i] = np.mean(neighbors)

        return {
            'spatial_scores': spatial_scores,
            'confidence_history': confidence_history,
            'num_steps': num_steps,
            'num_positions': num_positions,
        }


def plot_temporal_case_study(analysis_data, tokenizer, token_history,
                             start_pos, end_pos, save_path='temporal_case_study.pdf'):
    """
    Plot temporal consistency case study.
    Shows how correct tokens maintain consistency while incorrect ones oscillate.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [2, 1]})

    consecutive_counts = analysis_data['consecutive_counts']
    confidence_history = analysis_data['confidence_history']
    num_steps = analysis_data['num_steps']

    # Select positions to show
    positions = range(start_pos, end_pos)
    num_pos = end_pos - start_pos

    # Plot 1: Confidence trajectory
    ax1 = axes[0]
    steps = np.arange(num_steps)

    colors = plt.cm.viridis(np.linspace(0, 1, num_pos))

    for idx, pos in enumerate(positions):
        ax1.plot(steps, confidence_history[:, pos], 'o-',
                color=colors[idx], linewidth=1.5, markersize=4,
                label=f'Pos {pos}')

    ax1.set_xlabel('Denoising Step')
    ax1.set_ylabel('Prediction Confidence')
    ax1.set_title('(a) Confidence Trajectory Across Denoising Steps')
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.set_xlim(-0.5, num_steps - 0.5)
    ax1.set_ylim(0, 1)

    # Plot 2: Consecutive count heatmap
    ax2 = axes[1]

    counts_subset = consecutive_counts[:, start_pos:end_pos].T
    im = ax2.imshow(counts_subset, aspect='auto', cmap='YlOrRd',
                    vmin=0, vmax=num_steps)

    ax2.set_xlabel('Denoising Step')
    ax2.set_ylabel('Token Position')
    ax2.set_title('(b) Consecutive Consistency Count')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label('Count')

    # Set y-ticks to show actual positions
    ax2.set_yticks(range(num_pos))
    ax2.set_yticklabels([str(p) for p in positions])

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_spatial_case_study(analysis_data, step_idx,
                            start_pos, end_pos, save_path='spatial_case_study.pdf'):
    """
    Plot spatial consistency case study.
    Shows how correct tokens cluster with high-confidence neighbors.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 5))

    spatial_scores = analysis_data['spatial_scores']
    confidence_history = analysis_data['confidence_history']

    positions = np.arange(start_pos, end_pos)

    # Plot 1: Confidence at selected step
    ax1 = axes[0]
    conf = confidence_history[step_idx, start_pos:end_pos]
    bars1 = ax1.bar(positions, conf, color='steelblue', alpha=0.7, label='Self Confidence')
    ax1.set_ylabel('Confidence')
    ax1.set_title(f'(a) Token Confidence at Step {step_idx}')
    ax1.set_xlim(start_pos - 0.5, end_pos - 0.5)
    ax1.set_ylim(0, 1)
    ax1.axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='Threshold τ=0.9')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Plot 2: Spatial score at selected step
    ax2 = axes[1]
    spatial = spatial_scores[step_idx, start_pos:end_pos]
    bars2 = ax2.bar(positions, spatial, color='coral', alpha=0.7, label='Neighbor Avg Confidence')
    ax2.set_xlabel('Token Position')
    ax2.set_ylabel('Spatial Score')
    ax2.set_title(f'(b) Spatial Consistency Score (Neighbor Average)')
    ax2.set_xlim(start_pos - 0.5, end_pos - 0.5)
    ax2.set_ylim(0, 1)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Highlight regions
    # High self + high spatial = likely correct (green)
    # High self + low spatial = isolated, risky (red)
    for i, pos in enumerate(positions):
        if conf[i] > 0.8 and spatial[i] > 0.7:
            bars1[i].set_color('green')
            bars1[i].set_alpha(0.8)
            bars2[i].set_color('green')
            bars2[i].set_alpha(0.8)
        elif conf[i] > 0.8 and spatial[i] < 0.5:
            bars1[i].set_color('red')
            bars1[i].set_alpha(0.8)
            bars2[i].set_color('red')
            bars2[i].set_alpha(0.8)

    # Add legend for colors
    green_patch = mpatches.Patch(color='green', alpha=0.8, label='High conf + High spatial (reliable)')
    red_patch = mpatches.Patch(color='red', alpha=0.8, label='High conf + Low spatial (risky)')
    fig.legend(handles=[green_patch, red_patch], loc='upper center',
               bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=10)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


def plot_combined_motivation(save_path='motivation_figure.pdf'):
    """
    Create a combined motivation figure showing both temporal and spatial patterns.
    Uses synthetic data for illustration.
    """
    np.random.seed(42)

    fig = plt.figure(figsize=(12, 8))

    # Create grid for subplots
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    num_steps = 8
    steps = np.arange(num_steps)

    # ===== Temporal Consistency (Top Row) =====

    # (a) Confidence trajectory
    ax1 = fig.add_subplot(gs[0, 0])

    # Correct tokens: increasing confidence
    correct1 = 0.2 + 0.7 * (1 - np.exp(-0.5 * steps)) + np.random.normal(0, 0.02, num_steps)
    correct2 = 0.15 + 0.75 * (1 - np.exp(-0.4 * steps)) + np.random.normal(0, 0.02, num_steps)

    # Incorrect tokens: oscillating
    incorrect1 = 0.4 + 0.2 * np.sin(steps * 0.8) + np.random.normal(0, 0.05, num_steps)
    incorrect2 = 0.5 - 0.03 * steps + 0.15 * np.sin(steps * 1.2) + np.random.normal(0, 0.04, num_steps)

    ax1.plot(steps, np.clip(correct1, 0, 1), 'o-', color='#27ae60', linewidth=2,
             markersize=6, label='Correct token A')
    ax1.plot(steps, np.clip(correct2, 0, 1), 's-', color='#2ecc71', linewidth=2,
             markersize=6, label='Correct token B')
    ax1.plot(steps, np.clip(incorrect1, 0, 1), 'o--', color='#c0392b', linewidth=2,
             markersize=6, label='Incorrect token C')
    ax1.plot(steps, np.clip(incorrect2, 0, 1), 's--', color='#e74c3c', linewidth=2,
             markersize=6, label='Incorrect token D')

    ax1.fill_between(steps, 0.8, 1.0, alpha=0.1, color='green')
    ax1.set_xlabel('Denoising Step')
    ax1.set_ylabel('Confidence')
    ax1.set_title('(a) Confidence Trajectory')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.set_xlim(-0.3, num_steps - 0.7)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, linestyle='--', alpha=0.3)

    # (b) Consecutive count
    ax2 = fig.add_subplot(gs[0, 1])

    # Correct: high consecutive count
    count_correct = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    count_incorrect = np.array([1, 2, 1, 2, 3, 1, 2, 1])

    width = 0.35
    ax2.bar(steps - width/2, count_correct, width, color='#27ae60', alpha=0.8, label='Correct tokens')
    ax2.bar(steps + width/2, count_incorrect, width, color='#e74c3c', alpha=0.8, label='Incorrect tokens')

    ax2.set_xlabel('Denoising Step')
    ax2.set_ylabel('Consecutive Count')
    ax2.set_title('(b) Temporal Consistency Count')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.set_xlim(-0.5, num_steps - 0.5)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # ===== Spatial Consistency (Bottom Row) =====

    # (c) Token sequence with confidence
    ax3 = fig.add_subplot(gs[1, 0])

    num_tokens = 15
    positions = np.arange(num_tokens)

    # Create pattern: cluster of high confidence (correct) vs isolated high (incorrect)
    confidence = np.array([0.3, 0.4, 0.85, 0.88, 0.92, 0.90, 0.87, 0.4, 0.35, 0.88, 0.3, 0.4, 0.5, 0.45, 0.4])

    colors = []
    for i, c in enumerate(confidence):
        # Check neighbors
        neighbors = []
        for j in range(max(0, i-2), min(num_tokens, i+3)):
            if j != i:
                neighbors.append(confidence[j])
        neighbor_avg = np.mean(neighbors) if neighbors else 0

        if c > 0.8 and neighbor_avg > 0.7:
            colors.append('#27ae60')  # Green: high self + high neighbors
        elif c > 0.8 and neighbor_avg < 0.5:
            colors.append('#e74c3c')  # Red: high self + low neighbors (isolated)
        else:
            colors.append('#3498db')  # Blue: normal

    bars = ax3.bar(positions, confidence, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax3.axhline(y=0.85, color='gray', linestyle='--', alpha=0.5, label='Threshold')

    ax3.set_xlabel('Token Position')
    ax3.set_ylabel('Confidence')
    ax3.set_title('(c) Confidence Distribution Across Positions')
    ax3.set_xlim(-0.5, num_tokens - 0.5)
    ax3.set_ylim(0, 1.05)

    # Add annotations
    ax3.annotate('Coherent\nCluster', xy=(4, 0.95), fontsize=9, ha='center', color='#27ae60')
    ax3.annotate('Isolated\nHigh', xy=(9, 0.95), fontsize=9, ha='center', color='#e74c3c')
    ax3.grid(True, linestyle='--', alpha=0.3, axis='y')

    # (d) Spatial score
    ax4 = fig.add_subplot(gs[1, 1])

    # Compute spatial scores
    spatial_scores = []
    for i in range(num_tokens):
        neighbors = []
        for j in range(max(0, i-2), min(num_tokens, i+3)):
            if j != i:
                neighbors.append(confidence[j])
        spatial_scores.append(np.mean(neighbors) if neighbors else 0)
    spatial_scores = np.array(spatial_scores)

    ax4.bar(positions, spatial_scores, color='#9b59b6', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax4.axhline(y=0.7, color='gray', linestyle='--', alpha=0.5)

    ax4.set_xlabel('Token Position')
    ax4.set_ylabel('Spatial Score')
    ax4.set_title('(d) Spatial Consistency Score')
    ax4.set_xlim(-0.5, num_tokens - 0.5)
    ax4.set_ylim(0, 1.05)

    # Highlight the difference
    for i in range(num_tokens):
        if confidence[i] > 0.8:
            if spatial_scores[i] > 0.7:
                ax4.annotate('O', xy=(i, spatial_scores[i] + 0.05), fontsize=10,
                           ha='center', color='green', fontweight='bold')
            else:
                ax4.annotate('X', xy=(i, spatial_scores[i] + 0.05), fontsize=10,
                           ha='center', color='red', fontweight='bold')
    ax4.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add overall legend
    green_patch = mpatches.Patch(color='#27ae60', alpha=0.8, label='High conf + High spatial (reliable)')
    red_patch = mpatches.Patch(color='#e74c3c', alpha=0.8, label='High conf + Low spatial (isolated)')
    blue_patch = mpatches.Patch(color='#3498db', alpha=0.8, label='Low confidence')

    fig.legend(handles=[green_patch, red_patch, blue_patch],
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=10)

    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), bbox_inches='tight', dpi=300)
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    # Generate motivation figure with synthetic data
    plot_combined_motivation('motivation_figure.pdf')
    print("\nGenerated motivation figure with synthetic data.")
    print("For real case studies, integrate CaseStudyCollector into generate_trend_bonus()")
