"""Core TAESAN quantities (Park & Oh, ACCV 2026).

All functions work on plain NumPy arrays so that TAESAN can be applied to any
frozen classifier and any saliency method.
"""
import numpy as np

BALANCED = (0.7, 0.5)
EVIDENCE = (1.0, 0.5)


def border_ratio(saliency, margin=0.15, eps=1e-8):
    """Border evidence ratio B(x): saliency mass in the outer `margin` band / total mass.

    saliency: array (H, W) or (N, H, W), non-negative.
    """
    m = np.asarray(saliency, dtype=np.float64)
    if m.ndim == 2:
        m = m[None]
    _, h, w = m.shape
    bh, bw = int(round(margin * h)), int(round(margin * w))
    inner = np.zeros((h, w), bool)
    inner[bh:h - bh, bw:w - bw] = True
    total = m.sum(axis=(1, 2))
    border = m[:, ~inner].sum(axis=1)
    out = border / (total + eps)
    return out if out.size > 1 else out.item()


def faithfulness_gap(delta_top, delta_rand):
    """Faithfulness gap F(x) = confidence drop when the top-10% saliency region is
    occluded minus the drop under random occlusion of the same area."""
    return np.asarray(delta_top) - np.asarray(delta_rand)


def taesan_score(conf, F, B, alpha=BALANCED[0], beta=BALANCED[1]):
    """s_TAESAN(x) = s_conf(x) + alpha * F(x) - beta * B(x)."""
    return np.asarray(conf) + alpha * np.asarray(F) - beta * np.asarray(B)


def accept_top_coverage(score, coverage):
    """Protocol A: accept the top-`coverage` fraction of the population by `score`."""
    s = np.asarray(score)
    mask = np.zeros(len(s), bool)
    mask[np.argsort(-s, kind="stable")[: int(round(coverage * len(s)))]] = True
    return mask


def accept_threshold(score, tau):
    """Protocol B: accept when score >= tau (tau fixed on a calibration split)."""
    return np.asarray(score) >= tau


def calibration_threshold(cal_score, coverage):
    """tau_c: the (1 - c) quantile of the score on the calibration split."""
    return np.quantile(np.asarray(cal_score), 1 - coverage)


def seme_thresholds(F_ref, B_ref, low_q=0.2, high_q=0.8):
    """Severity thresholds (q_F^low, q_B^high), fixed once on a reference population
    and shared by every selector."""
    return np.quantile(np.asarray(F_ref), low_q), np.quantile(np.asarray(B_ref), high_q)


def severe_mismatch(F, B, thresholds):
    """Per-prediction indicator of the most severe evidence mismatch."""
    qf, qb = thresholds
    return (np.asarray(F) <= qf) | (np.asarray(B) >= qb)


def seme(F, B, accepted, thresholds):
    """Severe Evidence-Mismatch Exposure: fraction of accepted predictions that are severe."""
    acc = np.asarray(accepted, bool)
    return severe_mismatch(F, B, thresholds)[acc].mean()


def cem(F, B, accepted, delta_F=0.0, delta_B=0.3):
    """Confidence-Evidence Mismatch rate among accepted predictions (F < delta_F or B > delta_B)."""
    acc = np.asarray(accepted, bool)
    m = (np.asarray(F) < delta_F) | (np.asarray(B) > delta_B)
    return m[acc].mean()


def risk_coverage(score, risk, coverages=None):
    """Risk among accepted predictions at each coverage (Protocol A) and AURC,
    computed as the mean over the coverage grid 0.10, 0.11, ..., 1.00 (as in the paper)."""
    cov = np.round(np.arange(0.10, 1.0001, 0.01), 2) if coverages is None else np.asarray(coverages)
    r = np.asarray(risk, float)
    vals = np.array([r[accept_top_coverage(score, c)].mean() for c in cov])
    return cov, vals, vals.mean()
