"""
Visualization helpers for adversarial experiments.
"""

from .attacks import (
    visualize_attack,
    plot_attack_effectiveness,
    visualize_perturbation_analysis,
    plot_training_history,
    plot_overfitting_gap,
    plot_confidence_distributions,
    plot_shadow_confidence_distributions,
    plot_attack_roc_curve,
    plot_precision_recall_curve,
    plot_attack_metrics,
    plot_attack_accuracy_comparison,
    plot_accuracy_comparison,
    plot_privacy_utility_tradeoff,
    analyze_attack_decision_boundary,
    plot_decision_boundary,
)
from .styles import use_htb_style

__all__ = [
    "visualize_attack",
    "plot_attack_effectiveness",
    "visualize_perturbation_analysis",
    "use_htb_style",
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
