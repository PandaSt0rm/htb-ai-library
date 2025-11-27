import numpy as np
import pandas as pd
import pytest
import torch
import matplotlib.pyplot as plt

from htb_ai_library.viz import (
    plot_attack_effectiveness,
    visualize_attack,
    visualize_perturbation_analysis,
)
from htb_ai_library.visualization import (
    plot_training_history,
    plot_overfitting_gap,
    plot_confidence_distributions,
    plot_attack_roc_curve,
    plot_precision_recall_curve,
    plot_attack_metrics,
    plot_accuracy_comparison,
    plot_privacy_utility_tradeoff,
)


class IdentityModel(torch.nn.Module):
    def forward(self, inputs):
        batch = inputs.view(inputs.size(0), -1)
        logits = torch.stack(
            [batch.sum(dim=1), torch.zeros(batch.size(0), device=inputs.device)],
            dim=1,
        )
        return logits

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.ones(1))


def test_visualize_perturbation_analysis_accepts_tensor_inputs(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    results = [
        {
            "l2_norm": 0.5,
            "iterations": 3,
            "perturbation": torch.randn(2, requires_grad=True),
        }
    ]

    if torch.cuda.is_available():
        results.append(
            {
                "l2_norm": 0.6,
                "iterations": 5,
                "perturbation": torch.randn(2, device="cuda"),
            }
        )
    else:
        results.append(
            {
                "l2_norm": 0.6,
                "iterations": 5,
                "perturbation": torch.randn(2),
            }
        )

    results.append(
        {
            "l2_norm": 0.7,
            "iterations": 2,
            "perturbation": [0.0, 1.0],
        }
    )

    visualize_perturbation_analysis(results)


def test_visualize_attack_handles_images(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    model = IdentityModel()
    image = torch.ones(3, 4, 4)
    adv_image = image * 0.5

    visualize_attack(model, image, true_label=0, adv_image=adv_image, title="demo", num_classes=2)


def test_plot_attack_effectiveness(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    df = pd.DataFrame({"num_words": [1, 2, 3], "evasion_rate": [10, 50, 90]})

    plot_attack_effectiveness(df)


def test_visualize_perturbation_analysis_rejects_empty(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    with pytest.raises(ValueError):
        visualize_perturbation_analysis([])


def test_use_htb_style_applies_theme():
    from htb_ai_library.visualization import use_htb_style

    # Apply HTB style
    use_htb_style()

    # Check that key rcParams were updated with HTB colors
    assert plt.rcParams['figure.facecolor'] == "#141d2b"  # NODE_BLACK
    assert plt.rcParams['axes.facecolor'] == "#141d2b"  # NODE_BLACK
    assert plt.rcParams['axes.titlecolor'] == "#9fef00"  # HTB_GREEN
    assert plt.rcParams['axes.labelcolor'] == "#ffffff"  # WHITE
    assert plt.rcParams['grid.color'] == "#a4b1cd"  # HACKER_GREY


def test_use_htb_style_enables_grid():
    from htb_ai_library.visualization import use_htb_style

    use_htb_style()

    # Verify grid is enabled by default
    assert plt.rcParams['axes.grid'] is True


# =============================================================================
# Privacy Visualization Tests
# =============================================================================

def test_plot_training_history(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    history = {
        "train_losses": [1.0, 0.8, 0.6, 0.5],
        "val_losses": [1.1, 0.9, 0.7, 0.6],
        "train_accs": [0.5, 0.6, 0.7, 0.8],
        "val_accs": [0.45, 0.55, 0.65, 0.75],
    }

    # Test without save
    plot_training_history(history, "Test Training")

    # Test with save
    save_path = tmp_path / "plots" / "training.png"
    plot_training_history(history, "Test Training", save_path=str(save_path))
    assert save_path.exists()


def test_plot_training_history_single_epoch(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    history = {
        "train_losses": [0.5],
        "val_losses": [0.6],
        "train_accs": [0.7],
        "val_accs": [0.65],
    }

    plot_training_history(history, "Single Epoch")


def test_plot_overfitting_gap(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test without save
    plot_overfitting_gap(train_acc=0.95, test_acc=0.75)

    # Test with save
    save_path = tmp_path / "plots" / "gap.png"
    plot_overfitting_gap(train_acc=0.95, test_acc=0.75, save_path=str(save_path))
    assert save_path.exists()


def test_plot_overfitting_gap_no_gap(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test when train and test accuracy are similar
    plot_overfitting_gap(train_acc=0.80, test_acc=0.78)


def test_plot_confidence_distributions(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    probs_members = np.random.uniform(0.7, 1.0, 100)
    probs_non_members = np.random.uniform(0.5, 0.9, 100)

    # Test without save
    plot_confidence_distributions(probs_members, probs_non_members)

    # Test with save
    save_path = tmp_path / "plots" / "confidence.png"
    plot_confidence_distributions(probs_members, probs_non_members, save_path=str(save_path))
    assert save_path.exists()


def test_plot_confidence_distributions_small_sample(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    probs_members = np.array([0.9, 0.85, 0.95])
    probs_non_members = np.array([0.7, 0.65, 0.75])

    plot_confidence_distributions(probs_members, probs_non_members)


def test_plot_attack_roc_curve(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
    y_scores = np.array([0.1, 0.3, 0.8, 0.9, 0.2, 0.7, 0.85, 0.15, 0.6, 0.4])

    # Test without save
    auc = plot_attack_roc_curve(y_true, y_scores)

    assert isinstance(auc, float)
    assert 0 <= auc <= 1

    # Test with save
    save_path = tmp_path / "plots" / "roc.png"
    auc = plot_attack_roc_curve(y_true, y_scores, save_path=str(save_path))
    assert save_path.exists()


def test_plot_attack_roc_curve_perfect_classifier(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    auc = plot_attack_roc_curve(y_true, y_scores)

    # Perfect classifier should have AUC = 1
    assert auc == 1.0


def test_plot_precision_recall_curve(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
    y_scores = np.array([0.1, 0.3, 0.8, 0.9, 0.2, 0.7, 0.85, 0.15, 0.6, 0.4])

    # Test without save
    avg_precision = plot_precision_recall_curve(y_true, y_scores)

    assert isinstance(avg_precision, float)
    assert 0 <= avg_precision <= 1

    # Test with save
    save_path = tmp_path / "plots" / "pr.png"
    avg_precision = plot_precision_recall_curve(y_true, y_scores, save_path=str(save_path))
    assert save_path.exists()


def test_plot_attack_metrics(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    results = {
        "attack_accuracy": 0.75,
        "attack_auc": 0.82,
        "attack_precision": 0.78,
        "attack_recall": 0.72,
    }

    # Test without save
    plot_attack_metrics(results)

    # Test with save
    save_path = tmp_path / "plots" / "metrics.png"
    plot_attack_metrics(results, save_path=str(save_path))
    assert save_path.exists()


def test_plot_attack_metrics_edge_values(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test with perfect scores
    results = {
        "attack_accuracy": 1.0,
        "attack_auc": 1.0,
        "attack_precision": 1.0,
        "attack_recall": 1.0,
    }
    plot_attack_metrics(results)

    # Test with random guessing
    results = {
        "attack_accuracy": 0.5,
        "attack_auc": 0.5,
        "attack_precision": 0.5,
        "attack_recall": 0.5,
    }
    plot_attack_metrics(results)


def test_plot_accuracy_comparison(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test without save
    plot_accuracy_comparison(
        test_acc_baseline=0.85,
        test_acc_dp10=0.78,
        test_acc_dp3=0.65
    )

    # Test with save
    save_path = tmp_path / "plots" / "accuracy.png"
    plot_accuracy_comparison(
        test_acc_baseline=0.85,
        test_acc_dp10=0.78,
        test_acc_dp3=0.65,
        save_path=str(save_path)
    )
    assert save_path.exists()


def test_plot_accuracy_comparison_similar_values(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test when DP has minimal impact
    plot_accuracy_comparison(
        test_acc_baseline=0.80,
        test_acc_dp10=0.79,
        test_acc_dp3=0.77
    )


def test_plot_privacy_utility_tradeoff(monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test without save
    plot_privacy_utility_tradeoff(
        test_acc_baseline=0.85,
        test_acc_dp10=0.78,
        test_acc_dp3=0.65,
        mia_adv_baseline=0.15,
        mia_adv_dp10=0.08,
        mia_adv_dp3=0.02,
        final_epsilon_10=10.0,
        final_epsilon_3=3.0
    )

    # Test with save
    save_path = tmp_path / "plots" / "tradeoff.png"
    plot_privacy_utility_tradeoff(
        test_acc_baseline=0.85,
        test_acc_dp10=0.78,
        test_acc_dp3=0.65,
        mia_adv_baseline=0.15,
        mia_adv_dp10=0.08,
        mia_adv_dp3=0.02,
        final_epsilon_10=10.0,
        final_epsilon_3=3.0,
        save_path=str(save_path)
    )
    assert save_path.exists()


def test_plot_privacy_utility_tradeoff_extreme_epsilons(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    # Test with very different epsilon values
    plot_privacy_utility_tradeoff(
        test_acc_baseline=0.90,
        test_acc_dp10=0.85,
        test_acc_dp3=0.60,
        mia_adv_baseline=0.20,
        mia_adv_dp10=0.10,
        mia_adv_dp3=0.01,
        final_epsilon_10=50.0,
        final_epsilon_3=1.0
    )
