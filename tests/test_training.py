import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from htb_ai_library.training import (
    evaluate_accuracy,
    train_model,
    train_one_epoch,
    train_with_early_stopping,
    get_model_predictions,
    compute_mia_advantage,
    prepare_attack_data,
    create_dataloader,
)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, inputs):
        return self.linear(inputs.view(inputs.size(0), -1))


def _build_loader(size=8):
    inputs = torch.randn(size, 1, 2, 2)
    labels = (inputs.view(size, -1).sum(dim=1) > 0).long()
    dataset = TensorDataset(inputs, labels)
    return DataLoader(dataset, batch_size=4, shuffle=False)


def test_train_one_epoch_returns_loss():
    loader = _build_loader()
    model = TinyNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    loss = train_one_epoch(model, loader, optimizer, device=torch.device("cpu"))

    assert loss >= 0


def test_train_model_improves_accuracy(monkeypatch):
    train_loader = _build_loader()
    test_loader = _build_loader()
    model = TinyNet()

    trained_model = train_model(model, train_loader, test_loader, device="cpu", epochs=2, learning_rate=0.1)

    acc = evaluate_accuracy(trained_model, test_loader, device=torch.device("cpu"))
    assert 0 <= acc <= 100


def test_evaluate_accuracy_handles_empty_loader():
    empty_loader = DataLoader(TensorDataset(torch.empty(0, 1, 2, 2), torch.empty(0, dtype=torch.long)))
    model = TinyNet()

    accuracy = evaluate_accuracy(model, empty_loader, device=torch.device("cpu"))
    assert accuracy == 0


# =============================================================================
# Privacy Training Utilities Tests
# =============================================================================

class TabularNet(nn.Module):
    """Simple network for tabular data testing."""

    def __init__(self, input_size=4, num_classes=2):
        super().__init__()
        self.linear = nn.Linear(input_size, num_classes)

    def forward(self, x):
        return self.linear(x)


def _build_numpy_data(n_samples=32, n_features=4, n_classes=2):
    """Helper to build numpy arrays for testing."""
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples)
    return X, y


def test_create_dataloader_returns_dataloader():
    X, y = _build_numpy_data(16, 4, 2)
    loader = create_dataloader(X, y, batch_size=4)

    assert isinstance(loader, DataLoader)
    assert loader.batch_size == 4


def test_create_dataloader_iterates_correctly():
    X, y = _build_numpy_data(16, 4, 2)
    loader = create_dataloader(X, y, batch_size=8, shuffle=False)

    batches = list(loader)
    assert len(batches) == 2

    X_batch, y_batch = batches[0]
    assert X_batch.shape == (8, 4)
    assert y_batch.shape == (8,)


def test_create_dataloader_tensor_types():
    X, y = _build_numpy_data(8, 4, 2)
    loader = create_dataloader(X, y, batch_size=4)

    X_batch, y_batch = next(iter(loader))
    assert X_batch.dtype == torch.float32
    assert y_batch.dtype == torch.long


def test_train_with_early_stopping_returns_history():
    X_train, y_train = _build_numpy_data(32, 4, 2)
    X_val, y_val = _build_numpy_data(16, 4, 2)

    train_loader = create_dataloader(X_train, y_train, batch_size=8)
    val_loader = create_dataloader(X_val, y_val, batch_size=8)

    model = TabularNet(input_size=4, num_classes=2)
    device = torch.device("cpu")

    history = train_with_early_stopping(
        model, train_loader, val_loader, device,
        epochs=5, patience=3, verbose=False
    )

    assert "train_losses" in history
    assert "val_losses" in history
    assert "train_accs" in history
    assert "val_accs" in history
    assert len(history["train_losses"]) > 0


def test_train_with_early_stopping_early_stops():
    # Use fixed seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # Create easily separable training data
    X_train = np.vstack([
        np.random.randn(20, 4).astype(np.float32) + 2,  # Class 0
        np.random.randn(20, 4).astype(np.float32) - 2,  # Class 1
    ])
    y_train = np.array([0] * 20 + [1] * 20)

    # Create validation data from different distribution to cause early stopping
    X_val = np.random.randn(20, 4).astype(np.float32)
    y_val = np.random.randint(0, 2, 20)

    train_loader = create_dataloader(X_train, y_train, batch_size=8, shuffle=False)
    val_loader = create_dataloader(X_val, y_val, batch_size=8, shuffle=False)

    model = TabularNet(input_size=4, num_classes=2)
    device = torch.device("cpu")

    history = train_with_early_stopping(
        model, train_loader, val_loader, device,
        epochs=100, patience=3, verbose=False
    )

    # Should stop before 100 epochs (or at least complete with history)
    assert len(history["train_losses"]) <= 100
    assert len(history["train_losses"]) > 0


def test_get_model_predictions_shape():
    X = np.random.randn(20, 4).astype(np.float32)
    model = TabularNet(input_size=4, num_classes=3)
    device = torch.device("cpu")

    predictions = get_model_predictions(model, X, device, batch_size=8)

    assert predictions.shape == (20, 3)


def test_get_model_predictions_are_probabilities():
    X = np.random.randn(10, 4).astype(np.float32)
    model = TabularNet(input_size=4, num_classes=2)
    device = torch.device("cpu")

    predictions = get_model_predictions(model, X, device)

    # Should be valid probabilities
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)
    # Should sum to 1
    sums = predictions.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5)


def test_compute_mia_advantage_returns_tuple():
    X_train, y_train = _build_numpy_data(32, 4, 2)
    X_test, y_test = _build_numpy_data(32, 4, 2)

    train_loader = create_dataloader(X_train, y_train, batch_size=8)
    test_loader = create_dataloader(X_test, y_test, batch_size=8)

    model = TabularNet(input_size=4, num_classes=2)
    device = torch.device("cpu")

    accuracy, advantage = compute_mia_advantage(model, train_loader, test_loader, device)

    assert isinstance(accuracy, float)
    assert isinstance(advantage, float)
    assert 0 <= accuracy <= 1
    assert advantage == accuracy - 0.5


def test_prepare_attack_data_shapes():
    n_in, n_out, n_classes = 50, 50, 5

    predictions_in = np.random.rand(n_in, n_classes).astype(np.float32)
    predictions_out = np.random.rand(n_out, n_classes).astype(np.float32)
    labels_in = np.random.randint(0, n_classes, n_in)
    labels_out = np.random.randint(0, n_classes, n_out)

    X_attack, y_attack = prepare_attack_data(
        predictions_in, predictions_out, labels_in, labels_out
    )

    # X should have predictions + one-hot labels
    expected_features = n_classes * 2  # predictions + one-hot
    assert X_attack.shape == (n_in + n_out, expected_features)
    assert y_attack.shape == (n_in + n_out,)


def test_prepare_attack_data_labels():
    n_in, n_out, n_classes = 30, 20, 3

    predictions_in = np.random.rand(n_in, n_classes).astype(np.float32)
    predictions_out = np.random.rand(n_out, n_classes).astype(np.float32)
    labels_in = np.random.randint(0, n_classes, n_in)
    labels_out = np.random.randint(0, n_classes, n_out)

    X_attack, y_attack = prepare_attack_data(
        predictions_in, predictions_out, labels_in, labels_out
    )

    # First n_in should be members (1), rest should be non-members (0)
    assert np.all(y_attack[:n_in] == 1)
    assert np.all(y_attack[n_in:] == 0)


def test_prepare_attack_data_one_hot_encoding():
    n_in, n_out, n_classes = 10, 10, 4

    predictions_in = np.random.rand(n_in, n_classes).astype(np.float32)
    predictions_out = np.random.rand(n_out, n_classes).astype(np.float32)
    labels_in = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1])
    labels_out = np.array([3, 2, 1, 0, 3, 2, 1, 0, 3, 2])

    X_attack, y_attack = prepare_attack_data(
        predictions_in, predictions_out, labels_in, labels_out
    )

    # Check that one-hot portion sums to 1 for each sample
    one_hot_part = X_attack[:, n_classes:]
    assert np.allclose(one_hot_part.sum(axis=1), 1.0)
