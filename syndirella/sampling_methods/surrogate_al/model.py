import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from tqdm.auto import tqdm


DEFAULT_FFNN_MVE_CONFIG: Dict[str, Any] = {
    "hidden_dim": 256,
    "num_hidden_layers": 2,
    "dropout": 0.0,
    "batch_size": 64,
    "max_epochs": 50,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "patience": 10,
    "validation_fraction": 0.2,
    "device": "cpu",
    "trunk_depth": None,
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def validate_ffnn_mve_config(raw_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if raw_config is None:
        return dict(DEFAULT_FFNN_MVE_CONFIG)
    if not isinstance(raw_config, dict):
        raise ValueError(f"ffnn_mve must be a dict when provided, got {type(raw_config)}")

    unknown = set(raw_config.keys()) - set(DEFAULT_FFNN_MVE_CONFIG.keys())
    if unknown:
        raise ValueError(f"ffnn_mve has unsupported key(s): {sorted(unknown)}")

    cfg = dict(DEFAULT_FFNN_MVE_CONFIG)
    cfg.update(raw_config)

    if not _is_int(cfg["hidden_dim"]) or cfg["hidden_dim"] <= 0:
        raise ValueError(f"ffnn_mve.hidden_dim must be a positive integer, got {cfg['hidden_dim']}")
    if not _is_int(cfg["num_hidden_layers"]) or cfg["num_hidden_layers"] <= 0:
        raise ValueError(
            "ffnn_mve.num_hidden_layers must be a positive integer, "
            f"got {cfg['num_hidden_layers']}"
        )
    if not _is_real(cfg["dropout"]) or float(cfg["dropout"]) < 0.0 or float(cfg["dropout"]) >= 1.0:
        raise ValueError(f"ffnn_mve.dropout must be in [0, 1), got {cfg['dropout']}")
    if not _is_int(cfg["batch_size"]) or cfg["batch_size"] <= 0:
        raise ValueError(f"ffnn_mve.batch_size must be a positive integer, got {cfg['batch_size']}")
    if not _is_int(cfg["max_epochs"]) or cfg["max_epochs"] <= 0:
        raise ValueError(f"ffnn_mve.max_epochs must be a positive integer, got {cfg['max_epochs']}")
    if not _is_real(cfg["learning_rate"]) or float(cfg["learning_rate"]) <= 0.0:
        raise ValueError(
            f"ffnn_mve.learning_rate must be a positive number, got {cfg['learning_rate']}"
        )
    if not _is_real(cfg["weight_decay"]) or float(cfg["weight_decay"]) < 0.0:
        raise ValueError(
            f"ffnn_mve.weight_decay must be a non-negative number, got {cfg['weight_decay']}"
        )
    if not _is_int(cfg["patience"]) or cfg["patience"] <= 0:
        raise ValueError(f"ffnn_mve.patience must be a positive integer, got {cfg['patience']}")
    if cfg["patience"] > cfg["max_epochs"]:
        raise ValueError(
            "ffnn_mve.patience must be <= ffnn_mve.max_epochs, got "
            f"{cfg['patience']} > {cfg['max_epochs']}"
        )
    if (
        not _is_real(cfg["validation_fraction"])
        or float(cfg["validation_fraction"]) <= 0.0
        or float(cfg["validation_fraction"]) >= 1.0
    ):
        raise ValueError(
            "ffnn_mve.validation_fraction must be in (0, 1), "
            f"got {cfg['validation_fraction']}"
        )

    device = cfg["device"]
    if not isinstance(device, str) or device.strip() == "":
        raise ValueError(f"ffnn_mve.device must be a non-empty string, got {device}")

    trunk_depth = cfg.get("trunk_depth")
    if trunk_depth is not None:
        if not _is_int(trunk_depth) or trunk_depth <= 0:
            raise ValueError(
                f"ffnn_mve.trunk_depth must be a positive integer or null, got {trunk_depth}"
            )
        if trunk_depth > cfg["num_hidden_layers"]:
            raise ValueError(
                f"ffnn_mve.trunk_depth ({trunk_depth}) must be <= "
                f"ffnn_mve.num_hidden_layers ({cfg['num_hidden_layers']})"
            )

    cfg["dropout"] = float(cfg["dropout"])
    cfg["learning_rate"] = float(cfg["learning_rate"])
    cfg["weight_decay"] = float(cfg["weight_decay"])
    cfg["validation_fraction"] = float(cfg["validation_fraction"])
    cfg["device"] = device.strip()

    return cfg


class RFSurrogate:
    def __init__(self, *, random_state: int, n_estimators: int, max_depth: int):
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if len(X) == 0:
            raise ValueError("Cannot fit RF surrogate on empty dataset")
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        self._model.fit(X, y)
        self._is_fitted = True
        return None

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("RF surrogate must be fitted before prediction")
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if len(X) == 0:
            raise ValueError("Cannot predict with empty X")
        return self._model.predict(X)

    def predict_mean_variance(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("RF surrogate does not expose predictive variance")


class FFNNMVESurrogate:
    def __init__(self, input_dim: int, config: Dict[str, Any], seed: int):
        if not _is_int(input_dim) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}")

        self.input_dim = int(input_dim)
        self.config = validate_ffnn_mve_config(config)
        self.seed = int(seed)
        self._is_fitted = False
        self._torch = None
        self._nn = None
        self._model = None
        self._device = None

    def _ensure_torch(self) -> None:
        if self._torch is not None:
            return
        try:
            import torch
            from torch import nn
        except Exception as exc:
            raise ImportError(
                "ffnn_mve requires PyTorch. Install torch in the active environment."
            ) from exc
        self._torch = torch
        self._nn = nn

    def _set_seeds(self) -> None:
        torch = self._torch
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def _resolve_device(self):
        torch = self._torch
        requested = self.config["device"].lower()

        if requested == "cpu":
            return torch.device("cpu")
        if requested == "cuda":
            if not torch.cuda.is_available():
                import logging
                logging.getLogger(__name__).warning(
                    "ffnn_mve.device='cuda' requested but torch.cuda.is_available() is False "
                    "(CUDA runtime not linked — check LD_LIBRARY_PATH). Falling back to CPU."
                )
                return torch.device("cpu")
            return torch.device("cuda")
        if requested == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("ffnn_mve.device is 'mps' but MPS is not available")
            return torch.device("mps")

        raise ValueError(f"Unsupported ffnn_mve.device: {self.config['device']}")

    def _build_model(self):
        nn = self._nn
        hidden_dim = self.config["hidden_dim"]
        num_hidden_layers = self.config["num_hidden_layers"]
        dropout = self.config["dropout"]

        layers = [nn.Linear(self.input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])

        trunk = nn.Sequential(*layers)
        mean_head = nn.Linear(hidden_dim, 1)
        var_head = nn.Linear(hidden_dim, 1)
        softplus = nn.Softplus()

        class _MVEModel(nn.Module):
            def __init__(self, trunk_module, mean_module, var_module, softplus_module):
                super().__init__()
                self.trunk = trunk_module
                self.mean_head = mean_module
                self.var_head = var_module
                self.softplus = softplus_module

            def forward(self, x):
                h = self.trunk(x)
                mu = self.mean_head(h).squeeze(-1)
                raw_var = self.var_head(h).squeeze(-1)
                var = self.softplus(raw_var) + 1e-6
                return mu, var

        return _MVEModel(trunk, mean_head, var_head, softplus)

    def _gaussian_nll(self, y_true, mu, var):
        torch = self._torch

        if not torch.isfinite(mu).all():
            raise RuntimeError("NaN/Inf detected in predicted mu")
        if not torch.isfinite(var).all():
            raise RuntimeError("NaN/Inf detected in predicted variance")
        if (var <= 0).any():
            raise RuntimeError("Predicted variance must be strictly positive")

        loss_terms = 0.5 * (torch.log(var) + ((y_true - mu) ** 2) / var)
        if not torch.isfinite(loss_terms).all():
            raise RuntimeError("Non-finite Gaussian NLL terms encountered")

        loss = loss_terms.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite Gaussian NLL loss encountered")
        return loss

    def _split_train_val(self, X: np.ndarray, y: np.ndarray):
        n = len(X)
        if n == 0:
            raise ValueError("Cannot train FFNN-MVE on empty dataset")
        if n < 10:
            raise ValueError(f"FFNN-MVE requires at least 10 samples per group, got {n}")

        rng = np.random.default_rng(self.seed)
        indices = np.arange(n)
        rng.shuffle(indices)

        n_val = int(round(n * self.config["validation_fraction"]))
        n_train = n - n_val
        if n_val <= 0 or n_train <= 0:
            raise ValueError(
                "Invalid train/validation split. "
                f"n={n}, validation_fraction={self.config['validation_fraction']}, n_val={n_val}"
            )

        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

    def _check_model_parameters_finite(self) -> None:
        torch = self._torch
        for name, param in self._model.named_parameters():
            if not torch.isfinite(param).all():
                raise RuntimeError(f"Non-finite parameter encountered after optimizer step: {name}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        self._ensure_torch()
        torch = self._torch

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Unexpected input dimension: expected {self.input_dim}, got {X.shape[1]}"
            )

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        X_train, y_train, X_val, y_val = self._split_train_val(X, y)

        self._set_seeds()
        self._device = self._resolve_device()

        self._model = self._build_model().to(self._device)
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )

        X_train_t = torch.from_numpy(X_train).to(self._device)
        y_train_t = torch.from_numpy(y_train).to(self._device)
        X_val_t = torch.from_numpy(X_val).to(self._device)
        y_val_t = torch.from_numpy(y_val).to(self._device)

        dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
        batch_size = min(self.config["batch_size"], len(dataset))
        if batch_size <= 0:
            raise ValueError("Invalid FFNN-MVE batch_size after dataset capping")

        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0

        epoch_train_losses: List[float] = []
        epoch_val_losses: List[float] = []
        stopped_epoch: int = 0

        epoch_iterator = tqdm(
            range(self.config["max_epochs"]),
            desc="FFNN-MVE epochs",
            unit="epoch",
            leave=False,
            disable=not sys.stderr.isatty(),
        )

        for epoch_num, _ in enumerate(epoch_iterator):
            self._model.train()
            batch_losses: List[float] = []
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                mu, var = self._model(xb)
                loss = self._gaussian_nll(yb, mu, var)
                loss.backward()
                optimizer.step()
                self._check_model_parameters_finite()
                batch_losses.append(float(loss.item()))
            epoch_train_losses.append(float(np.mean(batch_losses)))
            stopped_epoch = epoch_num

            self._model.eval()
            with torch.no_grad():
                val_mu, val_var = self._model(X_val_t)
                val_loss = self._gaussian_nll(y_val_t, val_mu, val_var)

            val_loss_float = float(val_loss.item())
            if not np.isfinite(val_loss_float):
                raise RuntimeError("Validation loss became non-finite")
            epoch_val_losses.append(val_loss_float)

            epoch_iterator.set_postfix(
                train=f"{epoch_train_losses[-1]:.4f}",
                val=f"{val_loss_float:.4f}",
            )

            if val_loss_float < best_val_loss - 1e-12:
                best_val_loss = val_loss_float
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self._model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.config["patience"]:
                    break

        if best_state is None:
            raise RuntimeError("Failed to capture a valid FFNN-MVE checkpoint during training")

        try:
            self._model.load_state_dict(best_state)
        except Exception as exc:
            raise RuntimeError("Failed to restore best FFNN-MVE checkpoint") from exc

        self._is_fitted = True
        return {
            "train_loss": epoch_train_losses,
            "val_loss": epoch_val_losses,
            "stopped_epoch": stopped_epoch,
        }

    def _check_predict_input(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("FFNN-MVE surrogate must be fitted before prediction")
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if len(X) == 0:
            raise ValueError("Cannot predict with empty X")
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Unexpected input dimension: expected {self.input_dim}, got {X.shape[1]}"
            )
        return np.asarray(X, dtype=np.float32)

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        mu, _ = self.predict_mean_variance(X)
        return mu

    def predict_mean_variance(self, X: np.ndarray, task_id: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_torch()
        torch = self._torch

        X_np = self._check_predict_input(X)
        X_t = torch.from_numpy(X_np).to(self._device)

        self._model.eval()
        with torch.no_grad():
            mu_t, var_t = self._model(X_t)

        mu = mu_t.detach().cpu().numpy().astype(np.float64)
        var = var_t.detach().cpu().numpy().astype(np.float64)

        if not np.isfinite(mu).all():
            raise RuntimeError("NaN/Inf detected in FFNN-MVE mean predictions")
        if not np.isfinite(var).all():
            raise RuntimeError("NaN/Inf detected in FFNN-MVE variance predictions")
        if (var <= 0).any():
            raise RuntimeError("FFNN-MVE produced non-positive variance")

        return mu, var


class MultiTaskFFNNMVESurrogate:
    """FFNN-MVE with a shared trunk and per-task output heads for multi-task learning.

    Two models are created per run (one for r1, one for r2). Each model trains on data
    from all series simultaneously, with per-series mean/var heads sharing a common trunk.
    """

    def __init__(
        self,
        input_dim: int,
        config: Dict[str, Any],
        seed: int,
        task_ids: List[str],
        trunk_depth: Optional[int] = None,
    ):
        if not _is_int(input_dim) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim}")
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError("task_ids must be a non-empty list of unique strings")
        if len(task_ids) < 2:
            raise ValueError("MultiTaskFFNNMVESurrogate requires at least 2 tasks")

        self.input_dim = int(input_dim)
        self.config = validate_ffnn_mve_config(config)
        self.seed = int(seed)
        self.task_ids = list(task_ids)
        self._task_index: Dict[str, int] = {tid: i for i, tid in enumerate(self.task_ids)}

        n_hidden = self.config["num_hidden_layers"]
        if trunk_depth is None:
            self.trunk_depth = n_hidden
        else:
            if not _is_int(trunk_depth) or trunk_depth <= 0 or trunk_depth > n_hidden:
                raise ValueError(
                    f"trunk_depth must be a positive integer <= num_hidden_layers ({n_hidden}), "
                    f"got {trunk_depth}"
                )
            self.trunk_depth = int(trunk_depth)

        self._is_fitted = False
        self._torch = None
        self._nn = None
        self._model = None
        self._device = None

    def _ensure_torch(self) -> None:
        if self._torch is not None:
            return
        try:
            import torch
            from torch import nn
        except Exception as exc:
            raise ImportError(
                "ffnn_mve requires PyTorch. Install torch in the active environment."
            ) from exc
        self._torch = torch
        self._nn = nn

    def _set_seeds(self) -> None:
        torch = self._torch
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        np.random.seed(self.seed)

    def _resolve_device(self):
        torch = self._torch
        requested = self.config["device"].lower()
        if requested == "cpu":
            return torch.device("cpu")
        if requested == "cuda":
            if not torch.cuda.is_available():
                import logging
                logging.getLogger(__name__).warning(
                    "ffnn_mve.device='cuda' requested but CUDA unavailable. Falling back to CPU."
                )
                return torch.device("cpu")
            return torch.device("cuda")
        if requested == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("ffnn_mve.device is 'mps' but MPS is not available")
            return torch.device("mps")
        raise ValueError(f"Unsupported ffnn_mve.device: {self.config['device']}")

    def _build_model(self):
        torch = self._torch
        nn = self._nn
        hidden_dim = self.config["hidden_dim"]
        dropout = self.config["dropout"]
        n_tasks = len(self.task_ids)

        trunk_layers = [nn.Linear(self.input_dim, hidden_dim), nn.ReLU()]
        for _ in range(self.trunk_depth - 1):
            if dropout > 0.0:
                trunk_layers.append(nn.Dropout(dropout))
            trunk_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        trunk = nn.Sequential(*trunk_layers)

        mean_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_tasks)])
        var_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(n_tasks)])
        softplus = nn.Softplus()

        class _MultiTaskMVEModel(nn.Module):
            def __init__(self, trunk_m, mean_list, var_list, sp):
                super().__init__()
                self.trunk = trunk_m
                self.mean_heads = mean_list
                self.var_heads = var_list
                self.softplus = sp

            def forward(self, x, task_idx):
                h = self.trunk(x)
                mu = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
                raw_var = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
                for t_idx in range(len(self.mean_heads)):
                    mask = (task_idx == t_idx)
                    if mask.any():
                        h_t = h[mask]
                        mu[mask] = self.mean_heads[t_idx](h_t).squeeze(-1)
                        raw_var[mask] = self.var_heads[t_idx](h_t).squeeze(-1)
                var = self.softplus(raw_var) + 1e-6
                return mu, var

        return _MultiTaskMVEModel(trunk, mean_heads, var_heads, softplus)

    def _gaussian_nll(self, y_true, mu, var):
        torch = self._torch
        if not torch.isfinite(mu).all():
            raise RuntimeError("NaN/Inf detected in predicted mu")
        if not torch.isfinite(var).all():
            raise RuntimeError("NaN/Inf detected in predicted variance")
        if (var <= 0).any():
            raise RuntimeError("Predicted variance must be strictly positive")
        loss_terms = 0.5 * (torch.log(var) + ((y_true - mu) ** 2) / var)
        if not torch.isfinite(loss_terms).all():
            raise RuntimeError("Non-finite Gaussian NLL terms encountered")
        loss = loss_terms.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite Gaussian NLL loss encountered")
        return loss

    def _check_model_parameters_finite(self) -> None:
        torch = self._torch
        for name, param in self._model.named_parameters():
            if not torch.isfinite(param).all():
                raise RuntimeError(f"Non-finite parameter after optimizer step: {name}")

    def fit(
        self,
        X_by_task: Dict[str, np.ndarray],
        y_by_task: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        self._ensure_torch()
        torch = self._torch

        missing = set(self.task_ids) - set(X_by_task.keys())
        if missing:
            raise ValueError(f"Missing task data for: {sorted(missing)}")

        val_frac = self.config["validation_fraction"]
        X_train_parts: List[np.ndarray] = []
        y_train_parts: List[np.ndarray] = []
        idx_train_parts: List[np.ndarray] = []
        X_val_parts: List[np.ndarray] = []
        y_val_parts: List[np.ndarray] = []
        idx_val_parts: List[np.ndarray] = []

        for i, tid in enumerate(self.task_ids):
            X_t = np.asarray(X_by_task[tid], dtype=np.float32)
            y_t = np.asarray(y_by_task[tid], dtype=np.float32)
            if X_t.ndim != 2:
                raise ValueError(f"X for task {tid!r} must be 2D")
            if len(X_t) < 10:
                raise ValueError(
                    f"MultiTask FFNN-MVE requires >= 10 training samples per task. "
                    f"Task {tid!r} has {len(X_t)}."
                )
            if X_t.shape[1] != self.input_dim:
                raise ValueError(
                    f"Task {tid!r}: expected input_dim={self.input_dim}, got {X_t.shape[1]}"
                )
            n = len(X_t)
            n_val = int(round(n * val_frac))
            n_train = n - n_val
            if n_val <= 0 or n_train <= 0:
                raise ValueError(
                    f"Invalid train/val split for task {tid!r}: n={n}, val_frac={val_frac}"
                )
            rng = np.random.default_rng(self.seed + i)
            perm = rng.permutation(n)
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
            X_train_parts.append(X_t[train_idx])
            y_train_parts.append(y_t[train_idx])
            idx_train_parts.append(np.full(len(train_idx), i, dtype=np.int64))
            X_val_parts.append(X_t[val_idx])
            y_val_parts.append(y_t[val_idx])
            idx_val_parts.append(np.full(len(val_idx), i, dtype=np.int64))

        X_train = np.concatenate(X_train_parts)
        y_train = np.concatenate(y_train_parts)
        idx_train = np.concatenate(idx_train_parts)
        X_val = np.concatenate(X_val_parts)
        y_val = np.concatenate(y_val_parts)
        idx_val = np.concatenate(idx_val_parts)

        self._set_seeds()
        self._device = self._resolve_device()
        self._model = self._build_model().to(self._device)
        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )

        X_train_t = torch.from_numpy(X_train).to(self._device)
        y_train_t = torch.from_numpy(y_train).to(self._device)
        idx_train_t = torch.from_numpy(idx_train).to(self._device)
        X_val_t = torch.from_numpy(X_val).to(self._device)
        y_val_t = torch.from_numpy(y_val).to(self._device)
        idx_val_t = torch.from_numpy(idx_val).to(self._device)

        dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t, idx_train_t)
        batch_size = min(self.config["batch_size"], len(dataset))
        if batch_size <= 0:
            raise ValueError("Invalid FFNN-MVE batch_size after dataset capping")
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        epoch_train_losses: List[float] = []
        epoch_val_losses: List[float] = []
        stopped_epoch: int = 0

        epoch_iterator = tqdm(
            range(self.config["max_epochs"]),
            desc="MultiTask FFNN-MVE epochs",
            unit="epoch",
            leave=False,
            disable=not sys.stderr.isatty(),
        )

        for epoch_num, _ in enumerate(epoch_iterator):
            self._model.train()
            batch_losses: List[float] = []
            for xb, yb, ib in loader:
                optimizer.zero_grad(set_to_none=True)
                mu, var = self._model(xb, ib)
                loss = self._gaussian_nll(yb, mu, var)
                loss.backward()
                optimizer.step()
                self._check_model_parameters_finite()
                batch_losses.append(float(loss.item()))
            epoch_train_losses.append(float(np.mean(batch_losses)))
            stopped_epoch = epoch_num

            self._model.eval()
            with torch.no_grad():
                val_mu, val_var = self._model(X_val_t, idx_val_t)
                val_loss = self._gaussian_nll(y_val_t, val_mu, val_var)

            val_loss_float = float(val_loss.item())
            if not np.isfinite(val_loss_float):
                raise RuntimeError("Validation loss became non-finite")
            epoch_val_losses.append(val_loss_float)

            epoch_iterator.set_postfix(
                train=f"{epoch_train_losses[-1]:.4f}",
                val=f"{val_loss_float:.4f}",
            )

            if val_loss_float < best_val_loss - 1e-12:
                best_val_loss = val_loss_float
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self._model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.config["patience"]:
                    break

        if best_state is None:
            raise RuntimeError(
                "Failed to capture a valid MultiTask FFNN-MVE checkpoint during training"
            )
        try:
            self._model.load_state_dict(best_state)
        except Exception as exc:
            raise RuntimeError("Failed to restore best MultiTask FFNN-MVE checkpoint") from exc

        self._is_fitted = True
        return {
            "train_loss": epoch_train_losses,
            "val_loss": epoch_val_losses,
            "stopped_epoch": stopped_epoch,
        }

    def predict_mean_variance(self, X: np.ndarray, task_id: str) -> Tuple[np.ndarray, np.ndarray]:
        self._ensure_torch()
        torch = self._torch

        if not self._is_fitted or self._model is None:
            raise RuntimeError("MultiTask FFNN-MVE surrogate must be fitted before prediction")
        if task_id not in self._task_index:
            raise ValueError(f"Unknown task_id {task_id!r}. Known tasks: {self.task_ids}")
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        if len(X) == 0:
            raise ValueError("Cannot predict with empty X")
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Unexpected input dimension: expected {self.input_dim}, got {X.shape[1]}"
            )

        X_np = np.asarray(X, dtype=np.float32)
        X_t = torch.from_numpy(X_np).to(self._device)
        task_idx_t = torch.full(
            (len(X_np),), self._task_index[task_id], dtype=torch.long, device=self._device
        )

        self._model.eval()
        with torch.no_grad():
            mu_t, var_t = self._model(X_t, task_idx_t)

        mu = mu_t.detach().cpu().numpy().astype(np.float64)
        var = var_t.detach().cpu().numpy().astype(np.float64)

        if not np.isfinite(mu).all():
            raise RuntimeError("NaN/Inf detected in MultiTask FFNN-MVE mean predictions")
        if not np.isfinite(var).all():
            raise RuntimeError("NaN/Inf detected in MultiTask FFNN-MVE variance predictions")
        if (var <= 0).any():
            raise RuntimeError("MultiTask FFNN-MVE produced non-positive variance")

        return mu, var
