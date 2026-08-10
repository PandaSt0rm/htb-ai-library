"""
HTB AI Library: Common utilities for AI security modules.
"""

# core.py
from .core import (
    set_reproducibility,
    save_model,
    load_model,
    HTB_GREEN, NODE_BLACK, HACKER_GREY, WHITE,
    AZURE, NUGGET_YELLOW, MALWARE_RED, VIVID_PURPLE, AQUAMARINE,
    HTB_PALETTE, get_color, get_color_palette
)

# data subpackage
from .data import (
    get_mnist_loaders,
    download_sms_spam_dataset,
    mnist_denormalize,
    cifar_normalize,
    load_adult_census,
    load_purchase100,
    get_cifar10_loaders,
    get_cifar10_transform,
)

# models subpackage
from .models import (
    SimpleLeNet,
    SimpleCNN,
    MNISTClassifierWithDropout,
    ResNetCIFAR,
    CIFAR10CNN,
    MLP,
    AttackModel,
)

# training subpackage
from .training import (
    train_one_epoch,
    train_model,
    train_fixed_epochs,
    train_baseline_sgd,
    train_dp_sgd,
    evaluate_accuracy,
    evaluate_model,
    train_with_early_stopping,
    get_model_predictions,
    compute_mia_advantage,
    prepare_attack_data,
    create_dataloader,
)

# evaluation subpackage
from .evaluation import (
    evaluate_attack_effectiveness,
    analyze_model_confidence,
    print_attack_summary
)

# visualization subpackage
from .visualization import (
    visualize_attack,
    plot_attack_effectiveness,
    visualize_perturbation_analysis,
    use_htb_style,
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

__all__ = [
    # core
    "set_reproducibility",
    "save_model",
    "load_model",
    "HTB_GREEN", "NODE_BLACK", "HACKER_GREY", "WHITE", "AZURE",
    "NUGGET_YELLOW", "MALWARE_RED", "VIVID_PURPLE", "AQUAMARINE",
    "HTB_PALETTE", "get_color", "get_color_palette",
    # data
    "get_mnist_loaders",
    "download_sms_spam_dataset",
    "mnist_denormalize",
    "cifar_normalize",
    "load_adult_census",
    "load_purchase100",
    "get_cifar10_loaders",
    "get_cifar10_transform",
    # models
    "SimpleLeNet",
    "SimpleCNN",
    "MNISTClassifierWithDropout",
    "ResNetCIFAR",
    "CIFAR10CNN",
    "MLP",
    "AttackModel",
    # training
    "train_one_epoch",
    "train_model",
    "train_fixed_epochs",
    "train_baseline_sgd",
    "train_dp_sgd",
    "evaluate_accuracy",
    "evaluate_model",
    "train_with_early_stopping",
    "get_model_predictions",
    "compute_mia_advantage",
    "prepare_attack_data",
    "create_dataloader",
    # evaluation
    "evaluate_attack_effectiveness",
    "analyze_model_confidence",
    "print_attack_summary",
    # visualization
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
