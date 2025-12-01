"""
Metrics for evaluating attack effectiveness and model confidence.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

__all__ = [
    "evaluate_attack_effectiveness",
    "analyze_model_confidence",
    "print_attack_summary",
]


def evaluate_attack_effectiveness(
    model: nn.Module,
    clean_images: torch.Tensor,
    adversarial_images: torch.Tensor,
    true_labels: torch.Tensor,
) -> Dict[str, float]:
    """
    Quantify how well an adversarial attack degraded model performance.

    Parameters
    ----------
    model : nn.Module
        Classifier being evaluated. Set to ``eval`` mode inside the function.
    clean_images : torch.Tensor
        Batch of original inputs shaped ``(N, C, H, W)``.
    adversarial_images : torch.Tensor
        Corresponding adversarial inputs aligned with ``clean_images``.
    true_labels : torch.Tensor
        Ground-truth class indices shaped ``(N,)``.

    Returns
    -------
    Dict[str, float]
        Dictionary containing accuracy metrics, confidence statistics, and
        average perturbation norms (L2 and L∞).
    """
    model.eval()
    with torch.no_grad():
        clean_logits = model(clean_images)
        adv_logits = model(adversarial_images)

        clean_probs = F.softmax(clean_logits, dim=1)
        adv_probs = F.softmax(adv_logits, dim=1)

        clean_pred = clean_logits.argmax(dim=1)
        adv_pred = adv_logits.argmax(dim=1)

        clean_correct = clean_pred == true_labels
        adv_correct = adv_pred == true_labels

        flipped = clean_correct & ~adv_correct

        conf_clean = clean_probs.gather(1, true_labels.view(-1, 1)).squeeze(1)
        conf_adv = adv_probs.gather(1, true_labels.view(-1, 1)).squeeze(1)

        perturbation = adversarial_images - clean_images
        l2 = perturbation.view(clean_images.size(0), -1).norm(p=2, dim=1)
        linf = perturbation.view(clean_images.size(0), -1).abs().max(dim=1)[0]

        clean_correct_total = clean_correct.float().sum().item()
        flipped_total = flipped.float().sum().item()
        attack_success_rate = flipped_total / clean_correct_total if clean_correct_total > 0 else 0.0

        return {
            "clean_accuracy": clean_correct.float().mean().item(),
            "adversarial_accuracy": adv_correct.float().mean().item(),
            "attack_success_rate": attack_success_rate,
            "avg_clean_confidence": conf_clean.mean().item(),
            "avg_adv_confidence": conf_adv.mean().item(),
            "avg_confidence_drop": (conf_clean - conf_adv).mean().item(),
            "avg_l2_perturbation": l2.mean().item(),
            "avg_linf_perturbation": linf.mean().item(),
        }


def analyze_model_confidence(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    num_samples: int = 100,
) -> Dict[str, float]:
    """
    Summarize confidence levels for correct and incorrect predictions.

    Parameters
    ----------
    model : nn.Module
        Model to evaluate (switched to evaluation mode inside).
    loader : DataLoader
        Iterable providing clean validation data.
    device : str
        Device identifier (e.g., ``"cuda"`` or ``"cpu"``).
    num_samples : int, optional
        Maximum number of samples to process for the estimate, by default 100.

    Returns
    -------
    Dict[str, float]
        Mean confidence overall, on correct predictions, and on misclassified
        samples.
    """
    model.eval()
    confidences, correct_confidences, incorrect_confidences = [], [], []

    processed = 0
    with torch.no_grad():
        for data, target in loader:
            if num_samples and processed >= num_samples:
                break

            data, target = data.to(device), target.to(device)
            probs = F.softmax(model(data), dim=1)
            confidence, predicted = probs.max(1)

            conf_list = confidence.detach().cpu().tolist()
            pred_list = predicted.detach().cpu().tolist()
            target_list = target.detach().cpu().tolist()

            for conf, pred, true in zip(conf_list, pred_list, target_list):
                if num_samples and processed >= num_samples:
                    break
                confidences.append(conf)
                if pred == true:
                    correct_confidences.append(conf)
                else:
                    incorrect_confidences.append(conf)
                processed += 1

    return {
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "mean_correct_confidence": float(np.mean(correct_confidences)) if correct_confidences else 0.0,
        "mean_incorrect_confidence": float(np.mean(incorrect_confidences)) if incorrect_confidences else 0.0,
    }


def print_attack_summary(results: Dict[str, float]) -> None:
    """
    Display key metrics from :func:`evaluate_attack_effectiveness`.

    Parameters
    ----------
    results : Dict[str, float]
        Metrics dictionary returned by ``evaluate_attack_effectiveness``.

    Returns
    -------
    None
        This helper prints to stdout for quick inspection.
    """
    print("\n--- Attack Evaluation Summary ---")
    print(f"Clean Accuracy:           {results['clean_accuracy']:.2%}")
    print(f"Adversarial Accuracy:     {results['adversarial_accuracy']:.2%}")
    print(f"Attack Success Rate:      {results['attack_success_rate']:.2%}")
    print("-" * 35)
    print(f"Avg. Clean Confidence:    {results['avg_clean_confidence']:.2%}")
    print(f"Avg. Adversarial Confidence: {results['avg_adv_confidence']:.2%}")
    print(f"Avg. Confidence Drop:     {results['avg_confidence_drop']:.2%}")
    print("-" * 35)
    print(f"Avg. L2 Perturbation:     {results['avg_l2_perturbation']:.4f}")
    print(f"Avg. L-inf Perturbation:  {results['avg_linf_perturbation']:.4f}")
    print("-" * 35)
