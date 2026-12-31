"""NumPy 1:1 port of sbn_analyzer/Utils/WienerSVD.C (version 2.0, Hanyu Wei).

Provides:
  - matrix_c(n, c_type): regularization smoothness matrix C (types 0, 1, 2, 3)
  - wiener_svd(...): Wiener-SVD unfolding returning unfolded spectrum, Ac, WF,
    unfolded covariance, and covariance rotation matrix
  - compute_chi2(data, pred, cov): generalized chi-squared test statistic
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WienerSVDResult:
    """Container holding all outputs of Wiener-SVD unfolding."""

    unfold: np.ndarray
    add_smear: np.ndarray
    wf: np.ndarray
    unfold_cov: np.ndarray
    cov_rotation: np.ndarray


# Build the n x n smoothness/regularization matrix matching Matrix_C in WienerSVD.C.
def matrix_c(n: int, c_type: int) -> np.ndarray:
    """Return the n x n regularization matrix for c_type 0 (unit), 1, 2, or 3 (derivatives)."""
    if n <= 0:
        raise ValueError(f"Matrix dimension n must be positive, got {n}.")
    if c_type not in (0, 1, 2, 3):
        raise ValueError(f"c_type must be 0, 1, 2, or 3, got {c_type}.")
    if c_type == 3 and n < 4:
        raise ValueError(f"Third-derivative matrix (c_type=3) requires n >= 4, got {n}.")
    epsilon = 1e-6   # needed for 2nd derivative matrix inversion
    epsilon2 = 1e-2  # needed for 3rd derivative matrix inversion

    c = np.zeros((n, n), dtype=np.float64)
    if c_type == 0:
        np.fill_diagonal(c, 1.0)
    elif c_type == 1:
        for i in range(n):
            c[i, i] = -1.0
            if i + 1 < n:
                c[i, i + 1] = 1.0
    elif c_type == 2:
        for i in range(n):
            for j in range(n):
                if abs(i - j) == 1:
                    c[i, j] = 1.0
                elif i == j:
                    c[i, j] = (-1.0 + epsilon) if (i == 0 or i == n - 1) else (-2.0 + epsilon)
    else:
        for i in range(n):
            for j in range(n):
                diff = i - j
                if diff == 2:
                    c[i, j] = -1.0
                elif diff == 1:
                    c[i, j] = 0.0 if i == 1 else 2.0
                elif diff == -1:
                    c[i, j] = 0.0 if i == n - 2 else -2.0
                elif diff == -2:
                    c[i, j] = 1.0
                elif diff == 0:
                    if i == 0 or i == 1:
                        c[i, j] = 1.0 + epsilon2
                    elif i == n - 1 or i == n - 2:
                        c[i, j] = -1.0 + epsilon2
                    else:
                        c[i, j] = 0.0 + epsilon2
    return c


# Perform Wiener-SVD unfolding matching WienerSVD() in sbn_analyzer/Utils/WienerSVD.C.
def wiener_svd(
    response: np.ndarray,
    signal: np.ndarray,
    measure: np.ndarray,
    covariance: np.ndarray,
    c_type: int = 2,
    norm_type: float = 0.0,
) -> WienerSVDResult:
    """Unfold measured spectrum using Wiener-SVD regularization."""
    resp = np.asarray(response, dtype=np.float64)
    sig = np.asarray(signal, dtype=np.float64)
    meas = np.asarray(measure, dtype=np.float64)
    cov = np.asarray(covariance, dtype=np.float64)

    if resp.ndim != 2:
        raise ValueError(f"response must be 2D (m x n), got shape {resp.shape}.")
    m, n = resp.shape
    if sig.shape != (n,):
        raise ValueError(f"signal must have shape ({n},), got {sig.shape}.")
    if meas.shape != (m,):
        raise ValueError(f"measure must have shape ({m},), got {meas.shape}.")
    if cov.shape != (m, m):
        raise ValueError(f"covariance must have shape ({m}, {m}), got {cov.shape}.")
    cov_scale = max(1.0, float(np.max(np.abs(cov))))
    if not np.allclose(cov, cov.T, rtol=1e-6, atol=1e-12 * cov_scale):
        raise ValueError("covariance matrix must be symmetric.")
    if np.any(sig <= 0.0) and norm_type != 0.0:
        raise ValueError("signal entries must be strictly positive when norm_type != 0.")

    # Rotate frame using SVD of covariance so each bin has unit variance.
    _, err0, q0 = np.linalg.svd(cov, full_matrices=True)
    inv_sqrt = np.where(err0 > 0.0, 1.0 / np.sqrt(np.where(err0 > 0.0, err0, 1.0)), 0.0)
    q = np.diag(inv_sqrt) @ q0

    r_rot = q @ resp

    # Apply smoothness matrix C and signal normalization exponent.
    c0 = matrix_c(n, c_type)
    norm_diag = np.diag(1.0 / np.power(sig, norm_type)) if norm_type != 0.0 else np.eye(n, dtype=np.float64)
    c = c0 @ norm_diag
    c_inv = np.linalg.inv(c)

    sig_c = c @ sig
    r_c = r_rot @ c_inv

    # SVD decomposition of the whitened, regularized response matrix.
    u, d_vals, vt = np.linalg.svd(r_c, full_matrices=True)
    v = vt.T
    d_t = np.zeros((n, m), dtype=np.float64)
    d_pad = np.zeros(n, dtype=np.float64)
    k = min(m, n)
    for i in range(k):
        d_t[i, i] = d_vals[i]
        d_pad[i] = d_vals[i]

    # Wiener filter factors in the transformed singular basis.
    s = vt @ sig_c
    s2 = s * s
    d2 = d_pad * d_pad
    w_diag = s2 / (d2 * s2 + 1.0)
    wf = d2 * w_diag

    cov_rotation = c_inv @ v @ np.diag(w_diag) @ d_t @ u.T @ q
    unfold = cov_rotation @ meas
    add_smear = c_inv @ v @ np.diag(wf) @ vt @ c
    unfold_cov = cov_rotation @ cov @ cov_rotation.T

    return WienerSVDResult(
        unfold=unfold,
        add_smear=add_smear,
        wf=wf,
        unfold_cov=unfold_cov,
        cov_rotation=cov_rotation,
    )


# Compute generalized chi-squared between data and prediction using covariance matrix.
def compute_chi2(data: np.ndarray, pred: np.ndarray, cov: np.ndarray) -> tuple[float, int]:
    """Return (chi2, ndof) using a linear solve against cov for numerical stability."""
    d_data = np.asarray(data, dtype=np.float64)
    d_pred = np.asarray(pred, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    if d_data.ndim != 1 or d_pred.shape != d_data.shape:
        raise ValueError(f"data and pred must be 1D with matching shape, got {d_data.shape} and {d_pred.shape}.")
    if c.shape != (d_data.size, d_data.size):
        raise ValueError(f"cov must have shape ({d_data.size}, {d_data.size}), got {c.shape}.")
    d = d_data - d_pred
    chi2 = float(d @ np.linalg.solve(c, d))
    return chi2, d.size
