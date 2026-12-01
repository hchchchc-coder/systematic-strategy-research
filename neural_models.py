
"""
Neural network models for financial forecasting.

Implements a PyTorch multilayer perceptron for return and
volatility forecasting, together with mini-batch training
and expanding-window walk-forward evaluation.

Feature and target standardisation parameters are estimated
exclusively from the training data within each fold.
"""

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. Neural network architecture
# ============================================================

class ReturnMLP(nn.Module):
    """
    Fully connected multilayer perceptron for regression.

    Architecture:
        Input -> 64 -> 32 -> 16 -> 1

    Hidden layers use ReLU activation functions. Dropout is
    applied after the first two hidden layers to reduce
    overfitting.

    The output layer has no activation function, allowing
    unrestricted real-valued predictions.

    Parameters
    ----------
    input_dim : int
        Number of predictive input features.
    """

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        """
        Compute predictions through the neural network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, input_dim).

        Returns
        -------
        torch.Tensor
            Prediction vector of shape (batch_size,).
        """
        return self.network(x).squeeze(-1)


# ============================================================
# 2. Model training and prediction
# ============================================================

def fit_mlp(
    X_train,
    y_train,
    X_test,
    epochs=30,
    batch_size=256,
    learning_rate=0.001,
    seed=42
):
    """
    Train a neural network and generate out-of-sample predictions.

    The model minimises mean squared error using the AdamW
    optimiser. Dropout and weight decay provide regularisation.

    Parameters
    ----------
    X_train : numpy.ndarray
        Training feature matrix.
    y_train : numpy.ndarray
        Training target vector.
    X_test : numpy.ndarray
        Out-of-sample feature matrix.
    epochs : int
        Number of complete passes through the training dataset.
    batch_size : int
        Number of observations per optimisation step.
    learning_rate : float
        AdamW learning rate.
    seed : int
        PyTorch random seed for model initialisation and
        mini-batch shuffling.

    Returns
    -------
    numpy.ndarray
        Out-of-sample predictions in the original target units.

    Notes
    -----
    The training procedure uses a fixed number of epochs
    without validation-based early stopping.

    The same regression framework can be applied to daily
    returns or transformed volatility targets.
    """

    # Improve reproducibility of model initialisation,
    # dropout and mini-batch sampling.
    torch.manual_seed(seed)

    # --------------------------------------------------------
    # Feature standardisation
    # --------------------------------------------------------

    # Fit scaling parameters exclusively on training data.
    # Apply the same transformation to out-of-sample features
    # to prevent information leakage.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # --------------------------------------------------------
    # Target standardisation
    # --------------------------------------------------------

    # Standardising the regression target improves numerical
    # conditioning, particularly when daily financial returns
    # have small absolute magnitudes.
    #
    # Use a positive lower bound on the standard deviation
    # to avoid division by zero.
    y_mean = y_train.mean()
    y_std = max(y_train.std(), 1e-8)

    y_train = (y_train - y_mean) / y_std

    # --------------------------------------------------------
    # Tensor conversion and mini-batch construction
    # --------------------------------------------------------

    # Convert NumPy arrays to single-precision PyTorch tensors.
    X_train = torch.tensor(
        X_train, dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train, dtype=torch.float32
    )

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    )

    # Pair each feature vector with its corresponding target.
    dataset = TensorDataset(X_train, y_train)

    # Shuffle observations within the historical training
    # window. No testing observations enter the training loader.
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # --------------------------------------------------------
    # Model, loss function and optimiser
    # --------------------------------------------------------

    # Initialise a new neural network for this training window.
    model = ReturnMLP(X_train.shape[1])

    # Minimise the mean squared difference between predicted
    # and realised standardised target values.
    criterion = nn.MSELoss()

    # AdamW uses adaptive learning rates and decoupled weight
    # decay to optimise the network parameters.
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.001
    )

    # --------------------------------------------------------
    # Mini-batch training
    # --------------------------------------------------------

    for epoch in range(epochs):

        # Enable training behaviour, including dropout.
        model.train()

        for X_batch, y_batch in loader:

            # Clear gradients accumulated in the previous step.
            optimiser.zero_grad()

            # Forward propagation.
            predictions = model(X_batch)

            # Evaluate the regression loss.
            loss = criterion(predictions, y_batch)

            # Compute parameter gradients through
            # automatic differentiation.
            loss.backward()

            # Update network parameters.
            optimiser.step()

    # --------------------------------------------------------
    # Out-of-sample inference
    # --------------------------------------------------------

    # Switch to evaluation mode to disable dropout.
    model.eval()

    # Disable gradient tracking because parameter updates
    # are not required during inference.
    with torch.no_grad():
        predictions = model(X_test).numpy()

    # Reverse target standardisation to recover predictions
    # in the original target units.
    return predictions * y_std + y_mean


# ============================================================
# 3. Walk-forward neural network evaluation
# ============================================================

def walk_forward_mlp(X, y, splits):
    """
    Generate out-of-sample neural network predictions using
    chronological walk-forward validation.

    A new network is initialised and trained independently
    within each fold. Neither fitted parameters nor scaling
    statistics are carried over from previous folds.

    Parameters
    ----------
    X : numpy.ndarray
        Complete feature matrix of shape
        (n_samples, n_features).
    y : numpy.ndarray
        Complete target vector of shape (n_samples,).
    splits : list of tuples
        Chronologically ordered training and testing
        index arrays for each fold.

    Returns
    -------
    numpy.ndarray
        Out-of-sample predictions aligned with the original
        dataset. Observations outside the testing folds
        remain NaN.
    """
    predictions = np.full(len(y), np.nan)

    for i, (train, test) in enumerate(splits):

        print(
            "MLP training fold", i + 1,
            flush=True
        )

        # Train using historical observations and generate
        # predictions for the subsequent testing window.
        predictions[test] = fit_mlp(
            X[train],
            y[train],
            X[test]
        )

    return predictions
