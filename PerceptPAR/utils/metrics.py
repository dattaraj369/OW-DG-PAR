import torch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _to_probs(scores, score_type="prob"):
    """Convert scores to probabilities in [0, 1]."""
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    else:
        scores = np.asarray(scores, dtype=np.float64)

    if score_type == "logit":
        scores = 1.0 / (1.0 + np.exp(-scores))
    elif score_type != "prob":
        raise ValueError(f"score_type must be 'prob' or 'logit', got {score_type!r}")

    return scores


def _labels_to_numpy(labels):
    if isinstance(labels, torch.Tensor):
        return labels.detach().cpu().numpy()
    return np.asarray(labels)


def _attribute_confusion(y_true, y_pred):
    TP = int(np.sum((y_pred == 1) & (y_true == 1)))
    TN = int(np.sum((y_pred == 0) & (y_true == 0)))
    FP = int(np.sum((y_pred == 1) & (y_true == 0)))
    FN = int(np.sum((y_pred == 0) & (y_true == 1)))
    return TP, TN, FP, FN


def compute_per_attribute_metrics(scores, labels, threshold, score_type="prob"):
    """
    Per-attribute metrics for multi-label PAR.

    scores: [B, K] probabilities or logits
    labels: [B, K]
    threshold: global threshold or array-like [K]
    score_type: 'prob' (default) or 'logit'
    """
    probs = _to_probs(scores, score_type=score_type)
    labels = _labels_to_numpy(labels)

    B, K = labels.shape

    if np.ndim(threshold) == 0:
        thresholds = np.full(K, float(threshold))
    else:
        thresholds = np.asarray(threshold, dtype=np.float64)
        if thresholds.shape[0] != K:
            raise ValueError(f"threshold length {thresholds.shape[0]} != K={K}")

    preds = (probs > thresholds[np.newaxis, :]).astype(int)

    tp = np.zeros(K, dtype=np.int64)
    tn = np.zeros(K, dtype=np.int64)
    fp = np.zeros(K, dtype=np.int64)
    fn = np.zeros(K, dtype=np.int64)
    precision = np.zeros(K, dtype=np.float64)
    recall = np.zeros(K, dtype=np.float64)
    f1 = np.zeros(K, dtype=np.float64)
    ma = np.zeros(K, dtype=np.float64)
    ap = np.zeros(K, dtype=np.float64)
    auc = np.zeros(K, dtype=np.float64)

    for k in range(K):
        y_true = labels[:, k]
        y_pred = preds[:, k]
        y_score = probs[:, k]

        TP, TN, FP, FN = _attribute_confusion(y_true, y_pred)
        tp[k], tn[k], fp[k], fn[k] = TP, TN, FP, FN

        pos_acc = TP / (TP + FN + 1e-8)
        neg_acc = TN / (TN + FP + 1e-8)
        ma[k] = (pos_acc + neg_acc) / 2

        precision[k] = TP / (TP + FP + 1e-8)
        recall[k] = TP / (TP + FN + 1e-8)
        f1[k] = (
            2 * precision[k] * recall[k]
            / (precision[k] + recall[k] + 1e-8)
        )

        if len(np.unique(y_true)) > 1:
            try:
                ap[k] = average_precision_score(y_true, y_score)
            except ValueError:
                ap[k] = 0.0
            try:
                auc[k] = roc_auc_score(y_true, y_score)
            except ValueError:
                auc[k] = 0.0

    pred_pos_rate = preds.mean(axis=0)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mA": ma,
        "mAP": ap,
        "AUROC": auc,
        "pred_pos_rate": pred_pos_rate,
        "probs": probs,
        "preds": preds,
        "accuracy": float((preds == labels).mean()),
    }


def fit_per_attribute_thresholds(
    scores,
    labels,
    metric="f1",
    thresholds=None,
    score_type="prob",
):
    """
    Find optimal per-attribute threshold on provided split.

    Returns:
        best_thresholds: [K] array
        best_scores: [K] metric value at best threshold
    """
    probs = _to_probs(scores, score_type=score_type)
    labels = _labels_to_numpy(labels)

    _, K = labels.shape

    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    best_thresholds = np.full(K, 0.5, dtype=np.float64)
    best_scores = np.zeros(K, dtype=np.float64)

    metric_key = metric if metric != "ma" else "mA"

    for k in range(K):
        y_true = labels[:, k]
        y_score = probs[:, k]

        if len(np.unique(y_true)) < 2:
            best_thresholds[k] = 0.5
            best_scores[k] = 0.0
            continue

        best_val = -1.0
        best_th = 0.5

        for th in thresholds:
            y_pred = (y_score > th).astype(int)
            TP, TN, FP, FN = _attribute_confusion(y_true, y_pred)

            if metric_key == "f1":
                prec = TP / (TP + FP + 1e-8)
                rec = TP / (TP + FN + 1e-8)
                val = 2 * prec * rec / (prec + rec + 1e-8)
            elif metric_key == "mA":
                pos_acc = TP / (TP + FN + 1e-8)
                neg_acc = TN / (TN + FP + 1e-8)
                val = (pos_acc + neg_acc) / 2
            elif metric_key == "precision":
                val = TP / (TP + FP + 1e-8)
            elif metric_key == "recall":
                val = TP / (TP + FN + 1e-8)
            else:
                raise ValueError(f"Unsupported metric: {metric}")

            if val > best_val:
                best_val = val
                best_th = th

        best_thresholds[k] = best_th
        best_scores[k] = best_val

    return best_thresholds, best_scores


def compute_metrics(scores, labels, threshold, score_type="prob"):
    """
    Macro-averaged metrics over all attributes.

    scores: [B, K] — use score_type='prob' for EDL probabilities,
            score_type='logit' for raw logits.
    """
    per_attr = compute_per_attribute_metrics(
        scores,
        labels,
        threshold,
        score_type=score_type,
    )

    return {
        "accuracy": per_attr["accuracy"],
        "mA": float(np.mean(per_attr["mA"])),
        "precision": float(np.mean(per_attr["precision"])),
        "recall": float(np.mean(per_attr["recall"])),
        "f1": float(np.mean(per_attr["f1"])),
        "mAP": float(np.mean(per_attr["mAP"])),
        "AUROC": float(np.mean(per_attr["AUROC"])),
    }


def macro_metrics_from_per_attr(per_attr, indices=None):
    """Aggregate per-attribute arrays over a subset of attribute indices."""
    if indices is None:
        sl = slice(None)
    else:
        sl = indices

    return {
        "mA": float(np.mean(per_attr["mA"][sl])),
        "precision": float(np.mean(per_attr["precision"][sl])),
        "recall": float(np.mean(per_attr["recall"][sl])),
        "f1": float(np.mean(per_attr["f1"][sl])),
        "mAP": float(np.mean(per_attr["mAP"][sl])),
        "AUROC": float(np.mean(per_attr["AUROC"][sl])),
    }
