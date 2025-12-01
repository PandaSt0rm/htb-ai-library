"""
Multi-layer perceptron architectures for tabular data and attack models.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["MLP", "AttackModel"]


class MLP(nn.Module):
    """
    Multi-Layer Perceptron for classification tasks.

    Parameters
    ----------
    input_size : int
        Number of input features.
    hidden_layers : list[int]
        List of hidden layer sizes.
    num_classes : int
        Number of output classes.
    dropout : float, optional
        Dropout probability, by default 0.3.
    """

    def __init__(
        self,
        input_size: int,
        hidden_layers: list[int],
        num_classes: int,
        dropout: float = 0.3
    ) -> None:
        """Build a configurable MLP stack for tabular inputs."""
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        prev_size = input_size
        for hidden_size in hidden_layers:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.dropouts.append(nn.Dropout(dropout))
            prev_size = hidden_size

        self.output = nn.Linear(prev_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute logits for a batch of tabular features.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor shaped ``(batch, input_size)``.

        Returns
        -------
        torch.Tensor
            Raw logits shaped ``(batch, num_classes)``.
        """
        for layer, dropout in zip(self.layers, self.dropouts):
            x = F.relu(layer(x))
            x = dropout(x)
        return self.output(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        return F.softmax(self.forward(x), dim=1)


class AttackModel(nn.Module):
    """
    Binary classifier for membership inference attacks.

    Takes prediction vectors concatenated with one-hot labels as input.

    Parameters
    ----------
    input_size : int
        Number of input features.
    hidden_layers : list[int]
        List of hidden layer sizes.
    dropout : float, optional
        Dropout probability, by default 0.2.
    """

    def __init__(
        self,
        input_size: int,
        hidden_layers: list[int],
        dropout: float = 0.2
    ) -> None:
        """Construct a shallow binary classifier for attack features."""
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        prev_size = input_size
        for hidden_size in hidden_layers:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.dropouts.append(nn.Dropout(dropout))
            prev_size = hidden_size

        self.output = nn.Linear(prev_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute logits indicating membership vs non-membership.

        Parameters
        ----------
        x : torch.Tensor
            Attack features of shape ``(batch, input_size)`` combining
            prediction vectors and one-hot labels.

        Returns
        -------
        torch.Tensor
            Logits for the binary classes ``[non_member, member]``.
        """
        for layer, dropout in zip(self.layers, self.dropouts):
            x = F.relu(layer(x))
            x = dropout(x)
        return self.output(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        return F.softmax(self.forward(x), dim=1)
