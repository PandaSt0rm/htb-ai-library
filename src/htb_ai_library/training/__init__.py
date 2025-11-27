"""
Training utilities including epoch loops and evaluation helpers.
"""

from .loops import (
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

__all__ = [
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
]
