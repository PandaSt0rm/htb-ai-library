"""
Standardized model training and evaluation loops.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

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


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Run one supervised training epoch.

    Parameters
    ----------
    model : nn.Module
        Model to optimize (set to ``train`` mode inside the function).
    loader : DataLoader
        Iterable providing ``(inputs, targets)`` batches.
    optimizer : torch.optim.Optimizer
        Optimizer instance with parameters from ``model``.
    device : torch.device
        Device on which tensors and the model should reside.

    Returns
    -------
    float
        Mean cross-entropy loss over all samples in the epoch.
    """
    model.train()
    total_loss = 0.0
    count = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        count += x.size(0)

    return total_loss / max(count, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    *,
    device: str | torch.device,
    epochs: int = 5,
    learning_rate: float = 0.001,
) -> nn.Module:
    """
    Train a classifier for a fixed number of epochs and print validation accuracy.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_loader : DataLoader
        Batches of training data.
    test_loader : DataLoader
        Batches used for periodic evaluation after each epoch.
    device : str or torch.device
        Target device identifier (e.g., ``"cuda"`` or ``"cpu"``).
    epochs : int, optional
        Number of epochs to run, by default 5.
    learning_rate : float, optional
        Adam learning rate, by default 0.001.

    Returns
    -------
    nn.Module
        The trained model (left on ``device``).
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train_loader, optimizer, device)
        accuracy = evaluate_accuracy(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs}: Avg Loss = {avg_loss:.4f}, Test Accuracy = {accuracy:.2f}%")

    return model


def train_fixed_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    *,
    device: str | torch.device,
    epochs: int = 100,
    learning_rate: float = 0.001,
) -> Dict[str, List[float]]:
    """
    Train for a specified number of epochs and collect metrics.

    Parameters
    ----------
    model : nn.Module
        Model to optimize.
    train_loader : DataLoader
        Training batches.
    test_loader : DataLoader
        Validation or test batches evaluated after each epoch.
    device : str or torch.device
        Device for computation.
    epochs : int, optional
        Total epochs to run, by default 100.
    learning_rate : float, optional
        Adam learning rate, by default 0.001.

    Returns
    -------
    Dict[str, List[float]]
        History containing ``train_losses``, ``val_losses``, ``train_accs``, and ``val_accs``.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_losses': [], 'val_losses': [],
        'train_accs': [], 'val_accs': []
    }

    for epoch in tqdm(range(epochs), desc="Training"):
        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += y_batch.size(0)
            train_correct += (predicted == y_batch).sum().item()

        # Validation phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)

                val_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()

        # Record metrics
        history['train_losses'].append(train_loss / train_total)
        history['val_losses'].append(val_loss / val_total)
        history['train_accs'].append(train_correct / train_total)
        history['val_accs'].append(val_correct / val_total)

    return history


def train_baseline_sgd(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device | str,
    epochs: int = 20,
    learning_rate: float = 0.1,
    momentum: float = 0.9,
) -> nn.Module:
    """
    Train a model with SGD optimizer for fixed epochs.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_loader : DataLoader
        Training data loader.
    device : torch.device or str
        Device to train on.
    epochs : int
        Number of training epochs.
    learning_rate : float
        Learning rate for SGD.
    momentum : float
        Momentum for SGD.

    Returns
    -------
    model : nn.Module
        Trained model.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f} | Acc: {100.*correct/total:.2f}%")
    return model


def train_dp_sgd(
    model: nn.Module,
    train_loader: DataLoader,
    privacy_engine,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    epochs: int = 20,
    delta: float = 1e-5,
) -> Tuple[nn.Module, float]:
    """
    Train a model with DP-SGD using an attached privacy engine.

    Parameters
    ----------
    model : nn.Module
        Model to train (already wrapped by privacy engine).
    train_loader : DataLoader
        Training data loader (already wrapped by privacy engine).
    privacy_engine : PrivacyEngine
        Opacus privacy engine.
    optimizer : torch.optim.Optimizer
        Optimizer (already wrapped by privacy engine).
    device : torch.device or str
        Device to train on.
    epochs : int
        Number of training epochs.
    delta : float
        Privacy parameter delta for epsilon calculation.

    Returns
    -------
    model : nn.Module
        Trained model.
    final_epsilon : float
        Final privacy budget spent.
    """
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        epsilon = privacy_engine.get_epsilon(delta=delta)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f} | Acc: {100.*correct/total:.2f}% | ε: {epsilon:.2f}")
    return model, privacy_engine.get_epsilon(delta=delta)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device | str) -> float:
    """
    Compute top-1 accuracy for a classifier on the provided loader.

    Parameters
    ----------
    model : nn.Module
        Trained model to evaluate.
    loader : DataLoader
        Iterable yielding ``(inputs, targets)`` batches.
    device : torch.device or str
        Device to move data/model to for evaluation.

    Returns
    -------
    float
        Accuracy expressed as a percentage in ``[0, 100]``.
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100.0 * correct / max(total, 1)


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str = None
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate a model and return accuracy, predictions, and probabilities.

    Parameters
    ----------
    model : nn.Module
        Model to evaluate.
    data_loader : DataLoader
        Data loader for evaluation.
    device : torch.device or str, optional
        Device for computation. If None, uses model's current device.

    Returns
    -------
    accuracy : float
        Classification accuracy (0-1 scale).
    predictions : ndarray
        Predicted class labels.
    probabilities : ndarray
        Prediction probabilities for each class.
    """
    if device is None:
        device = next(model.parameters()).device

    model = model.to(device)
    model.eval()

    all_predictions = []
    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probs.cpu().numpy())
            all_labels.extend(y_batch.numpy())

    predictions = np.array(all_predictions)
    probabilities = np.array(all_probabilities)
    labels = np.array(all_labels)

    accuracy = (predictions == labels).mean()
    return accuracy, predictions, probabilities


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True
) -> DataLoader:
    """
    Wrap NumPy feature/label arrays into a PyTorch ``DataLoader``.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix shaped ``(n_samples, n_features)``.
    y : np.ndarray
        Integer class labels shaped ``(n_samples,)``.
    batch_size : int
        Number of samples per batch.
    shuffle : bool, optional
        Whether to shuffle the dataset each epoch, by default True.

    Returns
    -------
    DataLoader
        Loader yielding mini-batches suitable for training/testing.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 100,
    learning_rate: float = 0.001,
    patience: int = 10,
    verbose: bool = True
) -> Dict[str, List[float]]:
    """
    Train a model with early stopping.

    Parameters
    ----------
    model : nn.Module
        Model to train.
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    device : torch.device
        Device to train on.
    epochs : int, optional
        Maximum number of epochs, by default 100.
    learning_rate : float, optional
        Learning rate, by default 0.001.
    patience : int, optional
        Early stopping patience, by default 10.
    verbose : bool, optional
        Whether to print progress, by default True.

    Returns
    -------
    history : dict
        Training history with train_losses, val_losses, train_accs, val_accs.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        'train_losses': [], 'val_losses': [],
        'train_accs': [], 'val_accs': []
    }

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    iterator = tqdm(range(epochs), desc="Training") if verbose else range(epochs)

    for epoch in iterator:
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += y_batch.size(0)
            train_correct += (predicted == y_batch).sum().item()

        train_loss /= train_total
        train_acc = train_correct / train_total

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)

                val_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()

        val_loss /= val_total
        val_acc = val_correct / val_total

        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['train_accs'].append(train_acc)
        history['val_accs'].append(val_acc)

        if verbose:
            iterator.set_postfix({
                'train_loss': f'{train_loss:.4f}',
                'val_loss': f'{val_loss:.4f}',
                'val_acc': f'{val_acc:.4f}'
            })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history


def get_model_predictions(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256
) -> np.ndarray:
    """
    Generate softmax probability predictions for a NumPy feature matrix.

    Parameters
    ----------
    model : nn.Module
        Model that outputs class logits.
    X : np.ndarray
        Feature matrix to score.
    device : torch.device
        Device for running inference.
    batch_size : int, optional
        Batch size used during inference, by default 256.

    Returns
    -------
    np.ndarray
        Array of probabilities with shape ``(n_samples, n_classes)``.
    """
    model = model.to(device)
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.float32)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size)

    all_probs = []
    with torch.no_grad():
        for (X_batch,) in loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_probs)


def compute_mia_advantage(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    random_seed: int = 1337
) -> Tuple[float, float]:
    """
    Perform confidence-based Membership Inference Attack.

    Parameters
    ----------
    model : nn.Module
        Target model to attack.
    train_loader : DataLoader
        Training data loader (members).
    test_loader : DataLoader
        Test data loader (non-members).
    device : torch.device
        Device for computation.
    random_seed : int, optional
        Random seed for balanced sampling, by default 1337.

    Returns
    -------
    attack_accuracy : float
        Best achievable attack accuracy.
    attack_advantage : float
        Attack advantage (accuracy - 0.5).
    """
    model.eval()

    def get_confidence(loader: DataLoader) -> np.ndarray:
        """Compute maximum softmax confidence values for each sample in loader."""
        all_conf = []
        with torch.no_grad():
            for data, _ in loader:
                data = data.to(device)
                output = model(data)
                probs = torch.nn.functional.softmax(output, dim=1)
                conf = probs.max(dim=1).values.cpu().numpy()
                all_conf.extend(conf)
        return np.array(all_conf)

    train_confidence = get_confidence(train_loader)
    test_confidence = get_confidence(test_loader)

    n_samples = min(len(train_confidence), len(test_confidence))

    np.random.seed(random_seed)
    train_idx = np.random.choice(len(train_confidence), n_samples, replace=False)
    test_idx = np.random.choice(len(test_confidence), n_samples, replace=False)

    train_conf_balanced = train_confidence[train_idx]
    test_conf_balanced = test_confidence[test_idx]

    all_confidence = np.concatenate([train_conf_balanced, test_conf_balanced])
    all_labels = np.concatenate([np.ones(n_samples), np.zeros(n_samples)])

    thresholds = np.percentile(all_confidence, np.linspace(0, 100, 1000))
    best_accuracy = 0.0

    for threshold in thresholds:
        predictions = (all_confidence >= threshold).astype(int)
        accuracy = np.mean(predictions == all_labels)
        if accuracy > best_accuracy:
            best_accuracy = accuracy

    return best_accuracy, best_accuracy - 0.5


def prepare_attack_data(
    predictions_in: np.ndarray,
    predictions_out: np.ndarray,
    labels_in: np.ndarray,
    labels_out: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare data for training an attack model.

    Parameters
    ----------
    predictions_in : ndarray
        Model predictions for member samples.
    predictions_out : ndarray
        Model predictions for non-member samples.
    labels_in : ndarray
        True labels for member samples.
    labels_out : ndarray
        True labels for non-member samples.

    Returns
    -------
    X_attack : ndarray
        Attack model features (predictions + one-hot labels).
    y_attack : ndarray
        Attack model targets (1=member, 0=non-member).
    """
    num_classes = predictions_in.shape[1]

    labels_in_onehot = np.eye(num_classes)[labels_in]
    labels_out_onehot = np.eye(num_classes)[labels_out]

    X_in = np.concatenate([predictions_in, labels_in_onehot], axis=1)
    X_out = np.concatenate([predictions_out, labels_out_onehot], axis=1)

    y_in = np.ones(len(X_in), dtype=np.int64)
    y_out = np.zeros(len(X_out), dtype=np.int64)

    X_attack = np.concatenate([X_in, X_out], axis=0)
    y_attack = np.concatenate([y_in, y_out], axis=0)

    return X_attack, y_attack
