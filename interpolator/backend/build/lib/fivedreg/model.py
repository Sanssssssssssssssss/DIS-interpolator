from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import time


ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass
class MLPConfig:
    """
    Configuration for a lightweight fully-connected regression network.

    Parameters
    ----------
    input_dim : int
        Number of input features (5 for this coursework).
    hidden_dims : Sequence[int]
        Sizes of hidden layers, e.g. [64, 32, 16].
    output_dim : int
        Output dimension (1 for scalar regression).
    learning_rate : float
        Optimiser learning rate.
    max_epochs : int
        Maximum number of passes over the training data.
    batch_size : int
        Mini-batch size for stochastic optimisation.
    weight_decay : float
        L2 regularisation strength.
    device : str
        "cpu" or "cuda" (we only expect CPU for this coursework).
    verbose : bool
        If True, print basic training progress every few epochs.
    """

    input_dim: int = 5
    hidden_dims: Sequence[int] = (64, 32, 16)
    output_dim: int = 1
    learning_rate: float = 1e-3
    max_epochs: int = 200
    batch_size: int = 128
    weight_decay: float = 0.0
    device: str = "cpu"
    verbose: bool = False


class MLPRegressor(nn.Module):
    """
    Simple fully-connected regression network with a sklearn-like interface.

    Methods
    -------
    fit(X, y)
        Train the network on the given data (NumPy arrays or torch tensors).
    predict(X)
        Run the network in eval mode and return predictions as a NumPy array.
    """

    def __init__(self, config: Optional[MLPConfig] = None):
        super().__init__()
        self.config = config or MLPConfig()

        layers: list[nn.Module] = []
        in_dim = self.config.input_dim

        # Hidden layers
        for h in self.config.hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h

        # Output layer (scalar regression)
        layers.append(nn.Linear(in_dim, self.config.output_dim))

        self.net = nn.Sequential(*layers)

        self._device = torch.device(self.config.device)
        self.to(self._device)

        self._fitted: bool = False

    # ------- internal helpers -------

    def _to_tensor(self, X: ArrayLike) -> torch.Tensor:
        if isinstance(X, torch.Tensor):
            return X.to(self._device, dtype=torch.float32)
        X = np.asarray(X, dtype=np.float32)
        return torch.from_numpy(X).to(self._device)

    def _prepare_dataset(self, X: ArrayLike, y: ArrayLike) -> DataLoader:
        X_t = self._to_tensor(X)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        y_t = torch.from_numpy(y_arr).to(self._device)
        ds = TensorDataset(X_t, y_t)
        return DataLoader(
            ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False,
        )

    # ------- public API -------

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> list[float]:
        """
        Train the model on (X, y).

        Parameters
        ----------
        X : array-like of shape (N, D)
            Training features (NumPy array or torch tensor).
        y : array-like of shape (N,)
            Training targets.
        epochs : int, optional
            If provided, override config.max_epochs for this call.
        lr : float, optional
            If provided, override config.learning_rate for this call.

        Returns
        -------
        history : list[float]
            Per-epoch training loss (MSE) history.
        """
        self.train()

        max_epochs = int(epochs or self.config.max_epochs)
        learning_rate = float(lr or self.config.learning_rate)

        loader = self._prepare_dataset(X, y)

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=learning_rate,
            weight_decay=self.config.weight_decay,
        )
        criterion = nn.MSELoss()

        start_time = time.perf_counter()
        history: list[float] = []      # store per-epoch loss

        for epoch in range(1, max_epochs + 1):
            epoch_loss = 0.0
            num_batches = 0

            for xb, yb in loader:
                optimizer.zero_grad()
                preds = self.net(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)
            history.append(avg_loss)   # put avg loss

            if self.config.verbose and (
                epoch == 1 or epoch % 20 == 0 or epoch == max_epochs
            ):
                elapsed = time.perf_counter() - start_time
                print(
                    f"[Epoch {epoch:03d}/{max_epochs}] "
                    f"loss = {avg_loss:.4f} | elapsed = {elapsed:.1f}s"
                )

        self._fitted = True
        return history                   # return history


    @torch.no_grad()
    def predict(self, X: ArrayLike) -> np.ndarray:
        """
        Predict targets for new inputs X.

        Parameters
        ----------
        X : array-like of shape (N, D)
            Input features.

        Returns
        -------
        y_pred : np.ndarray of shape (N,)
            Predicted targets as a NumPy array on CPU.
        """
        if not self._fitted:
            # Not strictly necessary, but helps catch mistakes.
            raise RuntimeError("Model has not been fitted yet. Call `fit` first.")

        self.eval()
        X_t = self._to_tensor(X)
        preds = self.net(X_t)
        # Move back to CPU NumPy
        return preds.squeeze(-1).cpu().numpy()
