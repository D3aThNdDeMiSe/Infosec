import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def g_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """G-means = sqrt(recall_pos * recall_neg) with binary labels."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    recall_pos = tp / (tp + fn + 1e-8)
    recall_neg = tn / (tn + fp + 1e-8)
    return float(np.sqrt(recall_pos * recall_neg))


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "g_mean": g_mean(y_true, y_pred),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, probs))
    except ValueError:
        out["auc"] = float("nan")
    return out


def best_gmean_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Pick a validation threshold that balances both classes; all-one/all-zero gives G-mean 0."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probs)))
    best_t = 0.5
    best_g = -1.0
    for t in candidates:
        pred = (probs >= t).astype(np.int64)
        g = g_mean(y_true, pred)
        if g > best_g:
            best_g = float(g)
            best_t = float(t)
    return best_t, best_g


def eval_with_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (np.asarray(probs) >= threshold).astype(np.int64)
    out = eval_binary(y_true, pred, probs)
    out["threshold"] = float(threshold)
    return out
