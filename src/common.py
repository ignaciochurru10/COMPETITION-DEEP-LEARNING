"""Utilidades compartidas: carga de datos, métricas de la competición y guardado/validación de predicciones."""
import os
import random
import numpy as np
import torch

H, W = 80, 70
K = 40
EPS = 1e-6  # suelo de probabilidad: nunca un 0 exacto


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_train(x_path="data/X_train.npz", y_path="data/Y_train.npz"):
    X = np.load(x_path)["X"].astype(np.float32) / 255.0   # (n, 5600) en [0,1]
    y = np.load(y_path)["Y"].astype(np.int64)
    return X, y


def load_test(path):
    d = np.load(path)
    return d[d.files[0]].astype(np.float32) / 255.0


def fit_standardizer(X_train):
    """Media y std con SOLO el conjunto de entrenamiento (evita fuga de información)."""
    return float(X_train.mean()), float(X_train.std() + 1e-8)


def apply_standardizer(X, stats):
    mu, sd = stats
    return (X - mu) / sd


# ---------------------------------------------------------------- métricas de la competición
def m1_score(probs, y):
    """M1 = 0.7 * accuracy + 0.3 * top-3 accuracy (más alto = mejor)."""
    probs, y = np.asarray(probs), np.asarray(y)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    acc = (probs.argmax(1) == y).mean()
    acc3 = (top3 == y[:, None]).any(1).mean()
    return 0.7 * acc + 0.3 * acc3, acc, acc3


def m2_nll(probs, y):
    """M2 = NLL media (más bajo = mejor). Referencia 'no sé nada': log(40) = 3.689."""
    probs, y = np.asarray(probs), np.asarray(y)
    return float(-np.log(probs[np.arange(len(y)), y]).mean())


def to_probs(logits, temperature: float = 1.0):
    """Logits -> probabilidades con suelo EPS y filas que suman 1."""
    p = torch.softmax(torch.as_tensor(logits) / temperature, dim=1).detach().cpu().numpy().astype(np.float64)
    p = np.clip(p, EPS, None)
    return p / p.sum(1, keepdims=True)


# ---------------------------------------------------------------- formato de entrega
def check_predictions(P, n_test=None):
    """Lanza AssertionError si el formato no cumple las reglas de la competición."""
    assert P.ndim == 2 and P.shape[1] == K, f"shape {P.shape}, se esperaba (n, {K})"
    if n_test is not None:
        assert P.shape[0] == n_test, f"filas {P.shape[0]} != {n_test}"
    assert np.isfinite(P).all(), "hay NaN/inf"
    assert (P > 0).all(), "hay probabilidades exactamente 0 (o negativas)"
    assert np.allclose(P.sum(1), 1.0, atol=1e-6), "alguna fila no suma 1"


def save_predictions(P, group: int, out_dir="."):
    check_predictions(P)
    path = os.path.join(out_dir, f"predictions_group_{group}.npz")
    np.savez(path, Y=P)
    # releer y revalidar
    check_predictions(np.load(path)["Y"], len(P))
    return path
