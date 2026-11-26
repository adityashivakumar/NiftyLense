"""Optional multimodal estimators; PyTorch is imported only when requested."""

from __future__ import annotations

import copy

def build_attention_model(
    price_feature_count: int,
    text_feature_count: int,
    hidden_size: int = 32,
    dropout: float = 0.2,
):
    """Build a compact LSTM + cross-attention return regressor.

    Expected inputs are aligned fixed-length sequences with shapes
    ``(batch, lookback, feature_count)``. All modalities must be aligned using
    publication timestamps before the model is trained.
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Install the optional 'torch' package to use attention models.") from exc
    if price_feature_count < 1 or text_feature_count < 1 or hidden_size < 1:
        raise ValueError("Feature counts and hidden_size must be positive.")

    class PriceNewsAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.price_encoder = nn.LSTM(price_feature_count, hidden_size, batch_first=True)
            self.text_projection = nn.Linear(text_feature_count, hidden_size)
            self.cross_attention = nn.MultiheadAttention(hidden_size, num_heads=4 if hidden_size % 4 == 0 else 1, batch_first=True)
            self.norm = nn.LayerNorm(hidden_size)
            self.dropout = nn.Dropout(dropout)
            self.regressor = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2 or 1), nn.GELU(), nn.Linear(hidden_size // 2 or 1, 1))

        def forward(self, price_sequence, text_sequence):
            price_encoded, _ = self.price_encoder(price_sequence)
            text_encoded = self.text_projection(text_sequence)
            attended, _ = self.cross_attention(price_encoded, text_encoded, text_encoded, need_weights=False)
            pooled = self.norm(price_encoded + self.dropout(attended))[:, -1]
            return self.regressor(pooled).squeeze(-1)

    return PriceNewsAttention()


def train_attention_model(
    model,
    price_train,
    text_train,
    targets_train,
    price_validation,
    text_validation,
    targets_validation,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 6,
    learning_rate: float = 1e-3,
) -> dict[str, list[float] | int]:
    """Train in chronological batches with validation-based early stopping."""
    try:
        import numpy as np
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Install the optional 'torch' package to train attention models.") from exc
    train_price = np.asarray(price_train, dtype=np.float32)
    train_text = np.asarray(text_train, dtype=np.float32)
    train_targets = np.asarray(targets_train, dtype=np.float32).reshape(-1)
    valid_price = np.asarray(price_validation, dtype=np.float32)
    valid_text = np.asarray(text_validation, dtype=np.float32)
    valid_targets = np.asarray(targets_validation, dtype=np.float32).reshape(-1)
    if train_price.ndim != 3 or train_text.ndim != 3 or valid_price.ndim != 3 or valid_text.ndim != 3:
        raise ValueError("Price and text sequences must have shape (samples, lookback, features).")
    if not len(train_price) or len(train_price) != len(train_text) or len(train_price) != len(train_targets):
        raise ValueError("Training modalities and targets must have equal sample counts.")
    if len(valid_price) != len(valid_text) or len(valid_price) != len(valid_targets) or not len(valid_targets):
        raise ValueError("Validation modalities and targets must have equal, non-zero sample counts.")
    if train_price.shape[1] != train_text.shape[1] or valid_price.shape[1] != valid_text.shape[1]:
        raise ValueError("Price and text lookback lengths must match.")
    if epochs < 1 or batch_size < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, patience and learning_rate must be positive.")
    if not all(np.isfinite(array).all() for array in (train_price, train_text, train_targets, valid_price, valid_text, valid_targets)):
        raise ValueError("Training and validation arrays must contain only finite values.")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    training = TensorDataset(
        torch.from_numpy(train_price),
        torch.from_numpy(train_text),
        torch.from_numpy(train_targets),
    )
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=False)
    valid_inputs = (
        torch.from_numpy(valid_price).to(device),
        torch.from_numpy(valid_text).to(device),
    )
    valid_target_tensor = torch.from_numpy(valid_targets).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    history: dict[str, list[float] | int] = {"train_loss": [], "validation_loss": [], "best_epoch": 0}
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    waiting = 0
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch_price, batch_text, batch_target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(
                model(batch_price.to(device), batch_text.to(device)),
                batch_target.to(device),
            )
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_function(
                model(*valid_inputs), valid_target_tensor,
            ).cpu())
        history["train_loss"].append(float(np.mean(train_losses)))
        history["validation_loss"].append(validation_loss)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch + 1
            waiting = 0
        else:
            waiting += 1
            if waiting >= patience:
                break
    model.load_state_dict(best_state)
    return history


def late_fusion_predictions(
    price_predictions,
    text_predictions,
    price_weight: float = 0.5,
):
    """Blend separately trained modality forecasts on a shared validation/test window."""
    import numpy as np

    price = np.asarray(price_predictions, dtype=float).reshape(-1)
    text = np.asarray(text_predictions, dtype=float).reshape(-1)
    if price.size == 0 or price.size != text.size:
        raise ValueError("Price and text predictions must have the same non-zero length.")
    if not np.isfinite(price).all() or not np.isfinite(text).all():
        raise ValueError("Predictions must be finite.")
    if not 0 <= price_weight <= 1:
        raise ValueError("price_weight must be between zero and one.")
    return price_weight * price + (1 - price_weight) * text
