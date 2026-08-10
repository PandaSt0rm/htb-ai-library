"""
Visualization routines for adversarial attack analysis.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                            average_precision_score)

from .styles import (
    HTB_GREEN,
    NODE_BLACK,
    HACKER_GREY,
    WHITE,
    AZURE,
    NUGGET_YELLOW,
    MALWARE_RED,
    AQUAMARINE,
)

__all__ = [
    "visualize_attack",
    "plot_attack_effectiveness",
    "visualize_perturbation_analysis",
    "plot_training_history",
    "plot_overfitting_gap",
    "plot_confidence_distributions",
    "plot_shadow_confidence_distributions",
    "plot_attack_roc_curve",
    "plot_precision_recall_curve",
    "plot_attack_metrics",
    "plot_attack_accuracy_comparison",
    "plot_accuracy_comparison",
    "plot_privacy_utility_tradeoff",
    "analyze_attack_decision_boundary",
    "plot_decision_boundary",
]

PLOT_CONFIG = {
    "figsize": (12, 9),
    "dpi": 150,
    "font_size": 11,
    "title_size": 14,
    "label_size": 12,
}


def _setup_style():
    """Configure matplotlib for HTB theme."""
    plt.rcParams['figure.facecolor'] = NODE_BLACK
    plt.rcParams['axes.facecolor'] = NODE_BLACK
    plt.rcParams['axes.edgecolor'] = HACKER_GREY
    plt.rcParams['axes.labelcolor'] = WHITE
    plt.rcParams['axes.titlecolor'] = HTB_GREEN
    plt.rcParams['text.color'] = WHITE
    plt.rcParams['xtick.color'] = HACKER_GREY
    plt.rcParams['ytick.color'] = HACKER_GREY
    plt.rcParams['font.size'] = PLOT_CONFIG['font_size']
    plt.rcParams['axes.titlesize'] = PLOT_CONFIG['title_size']
    plt.rcParams['axes.labelsize'] = PLOT_CONFIG['label_size']
    plt.rcParams['grid.color'] = HACKER_GREY
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['legend.facecolor'] = NODE_BLACK
    plt.rcParams['legend.edgecolor'] = HACKER_GREY
    plt.rcParams['legend.labelcolor'] = WHITE


def visualize_attack(
    model: nn.Module,
    image: torch.Tensor,
    true_label: int,
    adv_image: torch.Tensor,
    title: str,
    num_classes: int = 10,
) -> None:
    """
    Visualize a clean image, adversarial counterpart, and probability profiles.
    """
    model.eval()
    device = next(model.parameters()).device
    image_dev, adv_image_dev = image.to(device), adv_image.to(device)

    with torch.no_grad():
        clean_probs = F.softmax(model(image_dev.unsqueeze(0)), dim=1).squeeze()
        adv_probs = F.softmax(model(adv_image_dev.unsqueeze(0)), dim=1).squeeze()
        clean_pred = clean_probs.argmax().item()
        adv_pred = adv_probs.argmax().item()

    perturbation = (adv_image_dev - image_dev).cpu()

    fig = plt.figure(figsize=(16, 10), facecolor=NODE_BLACK)
    gs = plt.GridSpec(2, 3, hspace=0.4, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image.cpu().permute(1, 2, 0).clamp(0, 1))
    ax1.set_title(f"Original: {clean_pred}", color=HTB_GREEN, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(adv_image.cpu().permute(1, 2, 0).clamp(0, 1))
    title_color = MALWARE_RED if adv_pred != true_label else HTB_GREEN
    ax2.set_title(f"Adversarial: {adv_pred}", color=title_color, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    pert_vis = (perturbation - perturbation.min()) / (perturbation.max() - perturbation.min() + 1e-8)
    ax3.imshow(pert_vis.permute(1, 2, 0))
    ax3.set_title("Perturbation", color=NUGGET_YELLOW, fontweight="bold")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, :])
    x = np.arange(num_classes)
    width = 0.4
    ax4.bar(x - width / 2, clean_probs.cpu().numpy()[:num_classes], width, color=AZURE, label="Clean")
    ax4.bar(x + width / 2, adv_probs.cpu().numpy()[:num_classes], width, color=MALWARE_RED, label="Adversarial")
    ax4.set_xlabel("Class", color=WHITE)
    ax4.set_ylabel("Probability", color=WHITE)
    ax4.legend()
    ax4.set_title("Class Probabilities", color=HTB_GREEN, fontweight="bold")

    fig.suptitle(title, color=HTB_GREEN, fontsize=20, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_attack_effectiveness(attack_results) -> None:
    """
    Plot attack effectiveness versus effort for a tabular results object.
    """
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=NODE_BLACK)
    ax.plot(attack_results["num_words"], attack_results["evasion_rate"], marker="o", color=AZURE)
    ax.fill_between(attack_results["num_words"], 0, attack_results["evasion_rate"], alpha=0.2, color=AZURE)
    ax.set_xlabel("Effort (e.g., Words Added, Epsilon)", fontsize=12, color=HTB_GREEN)
    ax.set_ylabel("Evasion Rate (%)", fontsize=12, color=HTB_GREEN)
    ax.set_title("Attack Effectiveness", fontsize=14, color=HTB_GREEN, fontweight="bold")
    plt.tight_layout()
    plt.show()


def visualize_perturbation_analysis(results) -> None:
    """
    Visualize perturbation characteristics collected from attack runs.
    """
    if not results:
        raise ValueError("No perturbation results provided for visualization.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=NODE_BLACK)
    fig.suptitle("Perturbation Analysis", color=HTB_GREEN, fontsize=16, fontweight="bold")

    l2_norms = [r["l2_norm"] for r in results]
    iterations = [r["iterations"] for r in results]

    axes[0].hist(l2_norms, bins=15, color=HTB_GREEN, alpha=0.7)
    axes[0].set_title("L2 Norm Distribution", color=HTB_GREEN)
    axes[0].set_xlabel("L2 Norm", color=WHITE)
    axes[0].set_ylabel("Frequency", color=WHITE)

    axes[1].hist(iterations, bins=range(1, max(iterations) + 2), color=AZURE, alpha=0.7)
    axes[1].set_title("Iterations Required", color=HTB_GREEN)
    axes[1].set_xlabel("Iterations", color=WHITE)

    def _to_numpy(tensor_like):
        """Convert torch tensors or array-likes to a NumPy array."""
        if isinstance(tensor_like, torch.Tensor):
            return tensor_like.detach().cpu().numpy()
        return np.asarray(tensor_like)

    l0_norms = [np.count_nonzero(_to_numpy(r["perturbation"])) for r in results]
    axes[2].hist(l0_norms, bins=15, color=NUGGET_YELLOW, alpha=0.7)
    axes[2].set_title("Sparsity (L0 Norm)", color=HTB_GREEN)
    axes[2].set_xlabel("Number of Pixels Modified", color=WHITE)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# -----------------------------------------------------------------------------
# Privacy Attack Visualizations
# -----------------------------------------------------------------------------

def plot_training_history(
    history: Dict[str, List[float]],
    title: str,
    save_path: Optional[str] = None
) -> None:
    """Plot training and validation loss/accuracy curves."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=PLOT_CONFIG['figsize'])
    epochs = range(1, len(history['train_losses']) + 1)

    axes[0].plot(epochs, history['train_losses'], color=AZURE, label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_losses'], color=AQUAMARINE, label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss', fontweight='bold')
    axes[0].legend(framealpha=0.8)
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_accs'], color=AZURE, label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_accs'], color=AQUAMARINE, label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy', fontweight='bold')
    axes[1].legend(framealpha=0.8)
    axes[1].grid(True)

    fig.suptitle(title, fontsize=16, color=HTB_GREEN, fontweight='bold')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def plot_overfitting_gap(
    train_acc: float,
    test_acc: float,
    save_path: Optional[str] = None
) -> None:
    """Visualize the overfitting gap that enables membership inference."""
    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    categories = ['Training Data\n(Members)', 'Test Data\n(Non-Members)']
    accuracies = [train_acc, test_acc]
    colors = [AQUAMARINE, MALWARE_RED]

    bars = ax.bar(categories, accuracies, color=colors, edgecolor=HACKER_GREY, linewidth=2)

    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{acc:.1%}', ha='center', va='bottom',
                color=WHITE, fontweight='bold', fontsize=14)

    gap = train_acc - test_acc
    mid_y = (train_acc + test_acc) / 2
    ax.annotate('', xy=(0.15, test_acc), xytext=(0.15, train_acc),
                arrowprops=dict(arrowstyle='<->', color=NUGGET_YELLOW, lw=3))
    ax.text(-0.35, mid_y, f'Gap: {gap:.1%}', color=NUGGET_YELLOW, fontweight='bold', fontsize=12)

    ax.set_ylim([0, 1.15])
    ax.set_ylabel('Accuracy')
    ax.set_title('Overfitting Gap: The Root Cause of Membership Inference',
                 color=HTB_GREEN, fontweight='bold')
    ax.grid(True, axis='y')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def plot_confidence_distributions(
    probs_members: np.ndarray,
    probs_non_members: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """Plot distribution of prediction confidence for members vs non-members."""
    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    bins = np.linspace(0.5, 1.0, 50)

    ax.hist(probs_members, bins=bins, alpha=0.7, color=AQUAMARINE,
            label='Members (Training Data)', density=True, edgecolor=NODE_BLACK)
    ax.hist(probs_non_members, bins=bins, alpha=0.7, color=MALWARE_RED,
            label='Non-Members (Holdout)', density=True, edgecolor=NODE_BLACK)

    ax.axvline(np.mean(probs_members), color=AQUAMARINE,
               linestyle='--', linewidth=2.5, label=f'Member Mean: {np.mean(probs_members):.3f}')
    ax.axvline(np.mean(probs_non_members), color=MALWARE_RED,
               linestyle='--', linewidth=2.5, label=f'Non-Member Mean: {np.mean(probs_non_members):.3f}')

    ax.set_xlabel('Maximum Prediction Confidence')
    ax.set_ylabel('Density')
    ax.set_title('Prediction Confidence Distribution: Members vs Non-Members',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(framealpha=0.8)
    ax.grid(True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def plot_attack_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None
) -> float:
    """Plot ROC curve for the membership inference attack. Returns AUC."""
    _setup_style()

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    ax.plot(fpr, tpr, color=HTB_GREEN, linewidth=2.5,
            label=f'Attack ROC (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color=HACKER_GREY,
            linestyle='--', linewidth=1.5, label='Random Guess')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Membership Inference Attack ROC Curve',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(loc='lower right', framealpha=0.8)
    ax.grid(True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()

    return roc_auc


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None
) -> float:
    """Plot precision-recall curve for the membership inference attack.

    Returns the average precision, the recall-weighted mean of the precision
    values. An unweighted mean over the threshold-indexed precision array is
    not average precision: the points are unevenly spaced in recall, so it
    silently mis-weights them.
    """
    _setup_style()

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    avg_precision = average_precision_score(y_true, y_scores)

    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    ax.plot(recall, precision, color=HTB_GREEN, linewidth=2.5,
            label=f'Attack PR (Avg Precision = {avg_precision:.3f})')

    baseline = np.mean(y_true)
    ax.axhline(y=baseline, color=HACKER_GREY,
               linestyle='--', linewidth=1.5, label=f'Baseline ({baseline:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Membership Inference Attack Precision-Recall Curve',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(loc='lower left', framealpha=0.8)
    ax.grid(True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()

    return avg_precision


def plot_attack_metrics(
    results: Dict[str, float],
    save_path: Optional[str] = None
) -> None:
    """Plot comparison of attack accuracy across different metrics."""
    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    metrics = ['Accuracy', 'AUC', 'Precision', 'Recall']
    values = [
        results['attack_accuracy'],
        results['attack_auc'],
        results['attack_precision'],
        results['attack_recall']
    ]

    colors = [HTB_GREEN, AZURE, NUGGET_YELLOW, AQUAMARINE]

    bars = ax.bar(metrics, values, color=colors, edgecolor=HACKER_GREY, linewidth=1.5)

    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{val:.3f}', ha='center', va='bottom',
                color=WHITE, fontweight='bold', fontsize=12)

    ax.axhline(y=0.5, color=MALWARE_RED, linestyle='--',
               linewidth=2, label='Random Guess (0.5)')

    ax.set_ylim([0, 1.15])
    ax.set_ylabel('Score')
    ax.set_title('Membership Inference Attack Performance Metrics',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(framealpha=0.8)
    ax.grid(True, axis='y')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def plot_accuracy_comparison(
    test_acc_baseline: float,
    test_acc_dp10: float,
    test_acc_dp3: float,
    save_path: Optional[str] = None
) -> None:
    """Create bar chart comparing model accuracies across privacy levels."""
    _setup_style()

    fig, ax = plt.subplots(figsize=(10, 6))

    models = ['Baseline\n(No DP)', 'DP-SGD\n(ε=10)', 'DP-SGD\n(ε=3)']
    accuracies = [test_acc_baseline, test_acc_dp10, test_acc_dp3]
    colors = [HTB_GREEN, AZURE, MALWARE_RED]

    bars = ax.bar(models, accuracies, color=colors, edgecolor=NODE_BLACK, linewidth=2)

    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + 2,
                f'{acc:.1f}%', ha='center', va='bottom', color=WHITE,
                fontsize=12, fontweight='bold')

    ax.set_ylabel('Test Accuracy (%)', fontsize=12, color=WHITE)
    ax.set_ylim(0, 85)
    ax.set_title('Privacy-Utility Tradeoff: Test Accuracy vs Privacy Budget',
                 fontsize=14, fontweight='bold', color=HTB_GREEN, pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, facecolor=NODE_BLACK)
    plt.close()


def plot_privacy_utility_tradeoff(
    test_acc_baseline: float,
    test_acc_dp10: float,
    test_acc_dp3: float,
    mia_adv_baseline: float,
    mia_adv_dp10: float,
    mia_adv_dp3: float,
    final_epsilon_10: float,
    final_epsilon_3: float,
    save_path: Optional[str] = None
) -> None:
    """Create dual-axis plot showing privacy-utility tradeoff."""
    _setup_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 9))

    test_accs = [test_acc_baseline, test_acc_dp10, test_acc_dp3]
    mia_advs = [mia_adv_baseline, mia_adv_dp10, mia_adv_dp3]
    eps_numeric = [100, final_epsilon_10, final_epsilon_3]

    ax1.plot(eps_numeric, test_accs, marker='o', linewidth=2, markersize=8, color=AZURE)
    ax1.axhline(test_acc_baseline, linestyle='--', linewidth=1, color=HTB_GREEN,
                alpha=0.7, label='Baseline')
    ax1.set_xlabel(r'Privacy Budget ($\varepsilon$)', fontsize=12, color=WHITE)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12, color=WHITE)
    ax1.set_title('Test Accuracy vs Privacy Budget', fontsize=12,
                  fontweight='bold', color=HTB_GREEN)
    ax1.set_xscale('log')
    ax1.invert_xaxis()
    ax1.legend(facecolor=NODE_BLACK, edgecolor=HACKER_GREY, labelcolor=WHITE)
    ax1.grid(True, alpha=0.3, linestyle='--')

    ax2.plot(eps_numeric, mia_advs, marker='o', linewidth=2, markersize=8, color=MALWARE_RED)
    ax2.axhline(mia_adv_baseline, linestyle='--', linewidth=1, color=HTB_GREEN,
                alpha=0.7, label='Baseline')
    ax2.set_xlabel(r'Privacy Budget ($\varepsilon$)', fontsize=12, color=WHITE)
    ax2.set_ylabel('MIA Advantage', fontsize=12, color=WHITE)
    ax2.set_title('Membership Inference Advantage vs Privacy Budget',
                  fontsize=12, fontweight='bold', color=HTB_GREEN)
    ax2.set_xscale('log')
    ax2.invert_xaxis()
    ax2.legend(facecolor=NODE_BLACK, edgecolor=HACKER_GREY, labelcolor=WHITE)
    ax2.grid(True, alpha=0.3, linestyle='--')

    for ax in [ax1, ax2]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, facecolor=NODE_BLACK)
    plt.close()


def plot_shadow_confidence_distributions(
    all_preds_in: List[np.ndarray],
    all_preds_out: List[np.ndarray],
    save_path: Optional[str] = None
) -> None:
    """
    Plot confidence distributions for shadow model members vs non-members.

    Parameters
    ----------
    all_preds_in : list of ndarray
        List of prediction arrays for member samples from each shadow model.
    all_preds_out : list of ndarray
        List of prediction arrays for non-member samples from each shadow model.
    save_path : str, optional
        Path to save the figure.
    """
    _setup_style()

    conf_members = np.concatenate([np.max(p, axis=1) for p in all_preds_in])
    conf_non_members = np.concatenate([np.max(p, axis=1) for p in all_preds_out])

    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])
    bins = np.linspace(0.5, 1.0, 50)

    ax.hist(conf_members, bins=bins, alpha=0.7, color=AQUAMARINE,
            label=f'Members (n={len(conf_members)})', density=True, edgecolor=NODE_BLACK)
    ax.hist(conf_non_members, bins=bins, alpha=0.7, color=MALWARE_RED,
            label=f'Non-Members (n={len(conf_non_members)})', density=True, edgecolor=NODE_BLACK)

    ax.axvline(np.mean(conf_members), color=AQUAMARINE,
               linestyle='--', linewidth=2.5, label=f'Member Mean: {np.mean(conf_members):.3f}')
    ax.axvline(np.mean(conf_non_members), color=MALWARE_RED,
               linestyle='--', linewidth=2.5, label=f'Non-Member Mean: {np.mean(conf_non_members):.3f}')

    ax.set_xlabel('Maximum Prediction Confidence')
    ax.set_ylabel('Density')
    ax.set_title('Shadow Model Confidence: Members vs Non-Members',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(framealpha=0.8)
    ax.grid(True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def plot_attack_accuracy_comparison(
    results: Dict[str, float],
    save_path: Optional[str] = None
) -> None:
    """
    Plot comparison of attack accuracy across different metrics.

    Parameters
    ----------
    results : dict
        Dictionary with keys: attack_accuracy, attack_auc, attack_precision, attack_recall.
    save_path : str, optional
        Path to save the figure.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    metrics = ['Accuracy', 'AUC', 'Precision', 'Recall']
    values = [
        results['attack_accuracy'],
        results['attack_auc'],
        results['attack_precision'],
        results['attack_recall']
    ]

    colors = [HTB_GREEN, AZURE, NUGGET_YELLOW, AQUAMARINE]

    bars = ax.bar(metrics, values, color=colors, edgecolor=HACKER_GREY, linewidth=1.5)

    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{val:.3f}', ha='center', va='bottom',
                color=WHITE, fontweight='bold', fontsize=12)

    ax.axhline(y=0.5, color=MALWARE_RED, linestyle='--',
               linewidth=2, label='Random Guess (0.5)')

    ax.set_ylim([0, 1.15])
    ax.set_ylabel('Score')
    ax.set_title('Membership Inference Attack Performance Metrics',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(framealpha=0.8)
    ax.grid(True, axis='y')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()


def analyze_attack_decision_boundary(
    attack_model: nn.Module,
    device: Optional[torch.device] = None,
    num_points: int = 100,
    num_classes: int = 2,
    classes: Optional[Sequence[int]] = None
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Analyze how attack predictions vary with confidence in the true class.

    The swept confidence is placed on the true class, and the remaining
    probability is spread evenly across the other classes. Placing it on a
    fixed class instead would sweep increasingly *incorrect* predictions
    whenever the true class differs, which measures how the attack treats
    mistakes rather than how it treats certainty.

    Parameters
    ----------
    attack_model : nn.Module
        Trained attack model.
    device : torch.device, optional
        Device for computation. If None, uses model's current device.
    num_points : int, optional
        Number of confidence points to evaluate, by default 100.
    num_classes : int, optional
        Number of classes the target model predicts, by default 2. The attack
        model's input width is twice this value.
    classes : sequence of int, optional
        Which true classes to probe. Defaults to (0, 1), which is every class
        for a binary target and the first two otherwise.

    Returns
    -------
    results : dict
        Dictionary keyed by true class, each holding 'confidences' and
        'membership_probs'.
    """
    if device is None:
        device = next(attack_model.parameters()).device
    if classes is None:
        classes = tuple(range(min(2, num_classes)))

    attack_model.eval()
    results = {}

    for true_class in classes:
        confidences = np.linspace(1.0 / num_classes, 1.0, num_points)
        membership_probs = []

        for conf in confidences:
            rest = (1.0 - conf) / (num_classes - 1)
            pred = np.full((1, num_classes), rest, dtype=np.float32)
            pred[0, true_class] = conf
            label_onehot = np.eye(num_classes)[true_class:true_class+1]
            feature = np.concatenate([pred, label_onehot], axis=1).astype(np.float32)

            with torch.no_grad():
                feature_tensor = torch.tensor(feature).to(device)
                output = attack_model(feature_tensor)
                prob = F.softmax(output, dim=1)[0, 1].cpu().item()

            membership_probs.append(prob)

        results[true_class] = {
            'confidences': confidences,
            'membership_probs': np.array(membership_probs)
        }

    return results


def plot_decision_boundary(
    boundary_analysis: Dict[int, Dict[str, np.ndarray]],
    save_path: Optional[str] = None
) -> None:
    """
    Plot attack decision boundary across confidence levels.

    Parameters
    ----------
    boundary_analysis : dict
        Output from analyze_attack_decision_boundary().
    save_path : str, optional
        Path to save the figure.
    """
    _setup_style()

    fig, ax = plt.subplots(figsize=PLOT_CONFIG['figsize'])

    palette = [AZURE, AQUAMARINE, NUGGET_YELLOW, MALWARE_RED, HTB_GREEN]
    for i, (cls, data) in enumerate(sorted(boundary_analysis.items())):
        ax.plot(data['confidences'], data['membership_probs'],
                color=palette[i % len(palette)], linewidth=2.5,
                label=f'True Class {cls}')

    ax.axhline(y=0.5, color=HACKER_GREY, linestyle='--', linewidth=1.5, label='Decision Threshold')
    ax.axvline(x=0.8, color=NUGGET_YELLOW, linestyle=':', linewidth=1.5, alpha=0.7)

    ax.set_xlabel('Prediction Confidence')
    ax.set_ylabel('Membership Probability')
    ax.set_title('Attack Model Decision Boundary',
                 color=HTB_GREEN, fontweight='bold')
    ax.legend(framealpha=0.8)
    ax.grid(True)

    # Span whatever confidence range was actually probed. A many-class target
    # starts near 1/num_classes, so a hardcoded 0.5 lower bound would clip it.
    sweeps = [d['confidences'] for d in boundary_analysis.values()]
    ax.set_xlim([min(s.min() for s in sweeps), max(s.max() for s in sweeps)])
    ax.set_ylim([0.0, 1.0])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=PLOT_CONFIG['dpi'], bbox_inches='tight',
                    facecolor=NODE_BLACK, edgecolor='none')
    plt.close()
