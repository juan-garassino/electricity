"""Low-level scikit-learn adapters: a Keras network, a PyTorch network and a pretrained time-series transformer, each
written as a plain scikit-learn regressor (BaseEstimator + RegressorMixin, fit(X, y) / predict(X)). No skorch, no
scikeras: this file is the whole trick.

Why: Darts' `SKLearnModel` turns a time series + covariates into a table (lags of the price, lags of the context
series, the calendar of the target day) and accepts ANY scikit-learn regressor. With these adapters, linear,
LightGBM, Keras, PyTorch and Chronos all sit behind the same interface and are scored the same way.

The scikit-learn contract, in short:
  - __init__ only stores its arguments (same names) → get_params / set_params / clone work for free
  - fit(X, y) learns, sets attributes ending in "_", returns self
  - predict(X) returns one prediction per row
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler


class _ScaledMixin:
    """Neural networks want standardised inputs and target: scale inside fit, undo inside predict."""

    def _fit_scalers(self, X, y):
        self.x_scaler_ = StandardScaler().fit(X)
        self.y_scaler_ = StandardScaler().fit(np.asarray(y, dtype=np.float32).reshape(-1, 1))
        return self.x_scaler_.transform(X).astype(np.float32), self.y_scaler_.transform(np.asarray(y, np.float32).reshape(-1, 1)).astype(np.float32)

    def _unscale(self, p):
        return self.y_scaler_.inverse_transform(np.asarray(p, dtype=np.float32).reshape(-1, 1)).ravel()


class KerasMLPRegressor(_ScaledMixin, RegressorMixin, BaseEstimator):
    """A Keras (TensorFlow) multilayer perceptron as a scikit-learn regressor."""

    def __init__(self, hidden=(64, 32), dropout=0.1, learning_rate=1e-3, epochs=200, batch_size=64, patience=20,
                 val_fraction=0.15, loss="huber", random_state=42):
        self.hidden, self.dropout, self.learning_rate, self.epochs = hidden, dropout, learning_rate, epochs
        self.batch_size, self.patience, self.val_fraction, self.loss, self.random_state = batch_size, patience, val_fraction, loss, random_state

    def fit(self, X, y):
        import keras
        keras.utils.set_random_seed(self.random_state)
        Xs, ys = self._fit_scalers(X, y)
        model = keras.Sequential([keras.Input((Xs.shape[1],))])
        for units in self.hidden:
            model.add(keras.layers.Dense(units, activation="relu"))
            model.add(keras.layers.Dropout(self.dropout))
        model.add(keras.layers.Dense(1))
        model.compile(optimizer=keras.optimizers.Adam(self.learning_rate), loss=self.loss)
        cut = int(len(Xs) * (1 - self.val_fraction))  # the LAST rows validate: time order is kept
        stop = keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)
        model.fit(Xs[:cut], ys[:cut], validation_data=(Xs[cut:], ys[cut:]), epochs=self.epochs,
                  batch_size=self.batch_size, callbacks=[stop], verbose=0, shuffle=True)
        self.model_ = model
        self.n_features_in_ = Xs.shape[1]
        return self

    def predict(self, X):
        Xs = self.x_scaler_.transform(X).astype(np.float32)
        return self._unscale(self.model_.predict(Xs, verbose=0, batch_size=1024))


class TorchMLPRegressor(_ScaledMixin, RegressorMixin, BaseEstimator):
    """The same network in plain PyTorch (no Lightning, no skorch) as a scikit-learn regressor."""

    def __init__(self, hidden=(64, 32), dropout=0.1, learning_rate=1e-3, epochs=200, batch_size=64, patience=20,
                 val_fraction=0.15, random_state=42):
        self.hidden, self.dropout, self.learning_rate, self.epochs = hidden, dropout, learning_rate, epochs
        self.batch_size, self.patience, self.val_fraction, self.random_state = batch_size, patience, val_fraction, random_state

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.manual_seed(self.random_state)
        Xs, ys = self._fit_scalers(X, y)
        layers, d = [], Xs.shape[1]
        for units in self.hidden:
            layers += [nn.Linear(d, units), nn.ReLU(), nn.Dropout(self.dropout)]
            d = units
        net = nn.Sequential(*layers, nn.Linear(d, 1))
        opt = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        loss_fn = nn.HuberLoss()
        cut = int(len(Xs) * (1 - self.val_fraction))
        Xt, yt = torch.from_numpy(Xs[:cut]), torch.from_numpy(ys[:cut])
        Xv, yv = torch.from_numpy(Xs[cut:]), torch.from_numpy(ys[cut:])
        best, best_state, waited = np.inf, None, 0
        g = torch.Generator().manual_seed(self.random_state)
        for _ in range(self.epochs):
            net.train()
            for idx in torch.randperm(len(Xt), generator=g).split(self.batch_size):
                opt.zero_grad()
                loss_fn(net(Xt[idx]), yt[idx]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_fn(net(Xv), yv))
            if v < best - 1e-6:
                best, waited = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.model_, self.n_features_in_ = net.eval(), Xs.shape[1]
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            p = self.model_(torch.from_numpy(self.x_scaler_.transform(X).astype(np.float32))).numpy()
        return self._unscale(p)


class ChronosRegressor(RegressorMixin, BaseEstimator):
    """A pretrained time-series transformer (Amazon Chronos-Bolt) as a scikit-learn regressor: transfer learning.

    Each row of X must START with the last `context` values of the price, oldest first (Darts SKLearnModel with
    lags=context puts them there). fit() learns nothing (zero-shot: the knowledge comes from pretraining on ~100k
    series); predict() returns the median forecast of the next day.
    """

    def __init__(self, model_id="amazon/chronos-bolt-small", context=256, batch_size=256):
        self.model_id, self.context, self.batch_size = model_id, context, batch_size

    def fit(self, X, y):
        from chronos import BaseChronosPipeline
        self.pipeline_ = BaseChronosPipeline.from_pretrained(self.model_id, device_map="cpu")
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        import torch
        ctx = torch.tensor(np.asarray(X, dtype=np.float32)[:, : self.context])
        out = []
        for i in range(0, len(ctx), self.batch_size):
            q, _ = self.pipeline_.predict_quantiles(ctx[i:i + self.batch_size], prediction_length=1, quantile_levels=[0.5])
            out.append(q[:, 0, 0].numpy())
        return np.concatenate(out)
