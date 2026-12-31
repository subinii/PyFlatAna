"""Wiener-SVD unfolding using flatrootfiles MC samples and SBND detector response.

Uses only physics spectra from Genproduction/flatrootfiles samples (either
pre-selected PyFlatAna Parquet files or raw .flat.root files via FlatAnalyzer).
From the detector ROOT file, only the response matrix R, systematic covariance
cov_syst, binning edges, and cross-section unit metadata are loaded; no paper
Data or MC distributions are read or plotted.

Generated PDFs per variable (top-right 'GENIE Simulation'):
  - <var>_unfolded.pdf             : Unfolded target vs Ac-smeared truth/prior (800x800)
  - <var>_before_after_ac.pdf      : MC truth before vs after Ac regularization (800x800)
  - <var>_true_vs_reg.pdf          : 2D True vs Regularized Ac matrix heatmap (800x600)
  - <var>_wf.pdf                   : Wiener filter weights vs SVD mode index (800x600)
  - <var>_private_vs_arxiv_true.pdf: Private vs arXiv GENIE AR23 (True, 800x800)
  - <var>_private_vs_arxiv_reg.pdf : Private vs arXiv GENIE AR23 (After Ac, 800x800)
  - <var>_before_after_with_arxiv.pdf: Before Ac, After Ac, and arXiv GENIE (800x800)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import uproot

from analyzer import FlatAnalyzer
from stack_hist import (
    DEFAULT_OUT_DIR,
    FIGSIZE,
    FIGSIZE_SUBPLOT,
    HEADER_SIZE,
    INTERACTION_LABEL,
    LABEL_SIZE,
    LEGEND_SIZE,
    PAD_MARGINS,
    PLOT_SPEC_MAP,
    PROJECT_ROOT,
    TICK_LABEL_PAD,
    TICK_SIZE,
    TKI_ANGLE_LABELS,
    TKI_ANGLE_TICKS,
    TKI_XSEC_EXP,
    format_generator_title,
    format_xsec_ylabel,
    infer_generator_label,
    tee_stdout,
)
from wiener_svd import WienerSVDResult, compute_chi2, wiener_svd

DEFAULT_DETECTOR_FILE = Path(
    os.environ.get(
        "PYFLATANA_DETECTOR_FILE",
        str(PROJECT_ROOT / "input" / "data_release-sbnd_numu_cc1p0pi.root"),
    )
)
ARXIV_GENIE_LABEL = "arXiv:2610.39042 GENIE v3.4.0 AR23_20i_00_000"
RELEASE_VAR_MAP: dict[str, str] = {
    "proton_p": "proton-p",
    "muon_p": "muon-p",
    "muon_cos_theta": "muon-dir_z",
    "proton_cos_theta": "proton-dir_z",
    "delta_p_T": "tki-del_Tp",
    "delta_phi_T": "tki-del_phi",
    "delta_alpha_T": "tki-del_alpha",
}
TKI_RELEASE_MAP: dict[str, str] = {
    k: v for k, v in RELEASE_VAR_MAP.items() if k.startswith("delta_")
}
VAR_XSEC_EXP: dict[str, int] = {
    "proton_p": -38,
    "muon_p": -38,
    "muon_cos_theta": -38,
    "proton_cos_theta": -38,
    **TKI_XSEC_EXP,
}
COLORS: tuple[str, ...] = ("#0033CC", "#CC1111", "#008844", "#CC7700", "#7733AA", "#0088AA")


@dataclass(frozen=True)
class DetectorModel:
    """Detector response matrix, systematic covariance, and binning for one variable."""

    var_key: str
    release_dir: str
    edges: np.ndarray
    bin_widths: np.ndarray
    xsec_unit: float
    response: np.ndarray
    cov_syst: np.ndarray


# Apply standardized inward major and minor ticks to an axes panel.
def _apply_panel_ticks(ax: Axes) -> None:
    """Configure major/minor ticks matching stack_hist.py styling."""
    ax.minorticks_on()
    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=True,
        right=True,
        length=6,
        pad=TICK_LABEL_PAD,
        labelsize=TICK_SIZE,
    )
    ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True, length=3)


# Create a 2x1 FIGSIZE_SUBPLOT figure with shared x-axis for overlay and bottom ratio panel.
def _style_two_panel() -> tuple[Figure, Axes, Axes]:
    """Return (fig, ax_top, ax_bot) using 3:1 height ratio on the 800x800 subplot canvas."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=FIGSIZE_SUBPLOT,
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    fig.subplots_adjust(
        left=PAD_MARGINS["left"],
        right=1.0 - PAD_MARGINS["right"],
        bottom=0.10,
        top=1.0 - 0.075,
    )
    _apply_panel_ticks(ax_top)
    _apply_panel_ticks(ax_bot)
    ax_top.tick_params(labelbottom=False)
    return fig, ax_top, ax_bot


# Convert a label string into a filesystem-safe tag for reverse-direction subfolders.
def _slugify(text: str) -> str:
    """Replace spaces and path separators with underscores for safe output directory names."""
    return "".join(ch if (ch.isalnum() or ch in {"_", "-", "."}) else "_" for ch in text.strip()).strip("_")


# Load only detector response, systematic covariance, and binning for one variable.
def load_detector_model(root_path: Path, var_key: str) -> DetectorModel:
    """Read R, cov_syst, bin edges/widths, and meta_xsec_unit without reading paper Data/MC."""
    if not root_path.is_file():
        raise FileNotFoundError(f"Detector response ROOT file not found: {root_path}")
    release_dir = RELEASE_VAR_MAP[var_key]

    with uproot.open(root_path) as tf:
        xsec_unit = float(np.asarray(tf["meta_xsec_unit"].values(), dtype=np.float64)[0])
        d = tf[release_dir]
        edges = np.asarray(d["plot_bin_width"].axis().edges(), dtype=np.float64)
        bin_widths = np.asarray(d["plot_bin_width"].values(), dtype=np.float64)
        response = np.asarray(d["response"].values(), dtype=np.float64)
        cov_syst = np.asarray(d["cov_syst"].values(), dtype=np.float64)

    return DetectorModel(
        var_key=var_key,
        release_dir=release_dir,
        edges=edges,
        bin_widths=bin_widths,
        xsec_unit=xsec_unit,
        response=response,
        cov_syst=cov_syst,
    )


# Load only the arXiv GENIE AR23 MC spectrum and its Ac matrix for GENIE-only overlay plots.
def load_arxiv_genie_ref(root_path: Path, var_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Read (xsec_ar23, A_c) from the release ROOT file without reading experimental data."""
    if not root_path.is_file():
        raise FileNotFoundError(f"arXiv reference ROOT file not found: {root_path}")
    release_dir = RELEASE_VAR_MAP[var_key]

    with uproot.open(root_path) as tf:
        d = tf[release_dir]
        xsec_ar23 = np.asarray(d["xsec_ar23"].values(), dtype=np.float64)
        ac_arxiv = np.asarray(d["A_c"].values(), dtype=np.float64)
    return xsec_ar23, ac_arxiv


# Compute per-bin truth cross section (cm^2 / target / bin) from a PyFlatAna DataFrame.
def sample_per_bin_xsec(
    df: pd.DataFrame,
    var_key: str,
    edges: np.ndarray,
    per_nucleon: bool = False,
    n_files: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sigma_per_bin, stat_err_per_bin) with underflow/overflow folded into edge bins."""
    values = df[var_key].to_numpy(dtype=np.float64)
    weights = df["weight"].to_numpy(dtype=np.float64)
    scale_factor = df["scale_factor"].to_numpy(dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & np.isfinite(scale_factor)
    values = np.clip(values[valid], edges[0], edges[-1])
    w = weights[valid] * scale_factor[valid] / max(1, n_files)
    if not per_nucleon:
        w = w * df["tgta"].to_numpy(dtype=np.float64)[valid]

    tot_w, _ = np.histogram(values, bins=edges, weights=w)
    tot_w2, _ = np.histogram(values, bins=edges, weights=w * w)
    return tot_w, np.sqrt(tot_w2)


# Configure x-axis ticks and label for kinematics and TKI variables.
def _apply_var_xaxis(ax: Axes, var_key: str, xlabel: str, edges: np.ndarray) -> None:
    """Apply angle ticks (0..175 step 25) for TKI angles and set axis limits/label."""
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    if var_key in {"delta_phi_T", "delta_alpha_T"}:
        ax.set_xticks(TKI_ANGLE_TICKS)
        ax.set_xticklabels(TKI_ANGLE_LABELS)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, loc="right")


# Fold a flatrootfiles target truth through R and unfold using a flatrootfiles prior.
def unfold_mc_pair(
    det: DetectorModel,
    prior_bin: np.ndarray,
    target_bin: np.ndarray,
    c_type: int,
    norm_type: float,
) -> WienerSVDResult:
    """Return WienerSVDResult using only detector (R, cov_syst) and MC spectra."""
    m_reco = det.response @ target_bin
    cov_stat = np.diag(np.maximum(m_reco, 0.0) * det.xsec_unit)
    cov_total = det.cov_syst + cov_stat
    return wiener_svd(
        response=det.response,
        signal=prior_bin,
        measure=m_reco,
        covariance=cov_total,
        c_type=c_type,
        norm_type=norm_type,
    )


# Draw 800x600 two-panel PDF comparing unfolded target against Ac-smeared truth and prior/extras.
def draw_unfolded_overlay(
    det: DetectorModel,
    res: WienerSVDResult,
    prior_label: str,
    prior_bin: np.ndarray,
    target_label: str,
    target_bin: np.ndarray,
    extra_preds: list[tuple[str, np.ndarray]],
    out_pdf: Path,
    per_nucleon: bool = False,
    gen_label: str = "GENIE Simulation",
) -> tuple[float, float, int]:
    """Save unfolded flatrootfiles target vs Ac-smeared MC overlay and return (chi2_target, chi2_prior, ndof)."""
    spec = PLOT_SPEC_MAP[det.var_key]
    _col, _title, xlabel, _bin_suffix, _nbins, _xmin, _xmax, legend_loc, ymax_scale, _fold = spec
    xsec_exp = VAR_XSEC_EXP[det.var_key]
    unit_scale = (10.0 ** (-xsec_exp)) / det.bin_widths
    edges = det.edges
    centers = 0.5 * (edges[:-1] + edges[1:])

    unf_diff = res.unfold * unit_scale
    unf_err = np.sqrt(np.maximum(np.diag(res.unfold_cov), 0.0)) * unit_scale
    target_reg = res.add_smear @ target_bin
    target_reg_diff = target_reg * unit_scale
    prior_reg = res.add_smear @ prior_bin
    prior_reg_diff = prior_reg * unit_scale

    chi2_target, ndof = compute_chi2(res.unfold, target_reg, res.unfold_cov)
    chi2_prior, _ = compute_chi2(res.unfold, prior_reg, res.unfold_cov)

    fig, ax_top, ax_bot = _style_two_panel()
    ax_top.errorbar(
        centers,
        unf_diff,
        yerr=unf_err,
        fmt="o",
        color="#111111",
        markersize=4.5,
        elinewidth=1.3,
        capsize=2.0,
        label=f"Unfolded {target_label}",
        zorder=5,
    )
    ax_top.stairs(
        target_reg_diff,
        edges,
        color=COLORS[0],
        linestyle="-",
        linewidth=1.9,
        label=rf"$A_c\cdot${target_label} ($\chi^2$/ndof={chi2_target:.2f}/{ndof})",
        zorder=3,
    )
    y_peak = max(
        float(np.max(unf_diff + unf_err)) if unf_diff.size else 0.0,
        float(np.max(target_reg_diff)) if target_reg_diff.size else 0.0,
    )

    valid_t = target_reg_diff > 0.0
    unf_ratio = np.full_like(unf_diff, np.nan, dtype=np.float64)
    unf_rerr = np.full_like(unf_diff, np.nan, dtype=np.float64)
    unf_ratio[valid_t] = unf_diff[valid_t] / target_reg_diff[valid_t]
    unf_rerr[valid_t] = unf_err[valid_t] / target_reg_diff[valid_t]

    ax_bot.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    ax_bot.grid(axis="y", linestyle=":", color="#888888", alpha=0.4)
    ax_bot.stairs(
        1.0 + np.where(valid_t, unf_rerr, 0.0),
        edges,
        baseline=1.0 - np.where(valid_t, unf_rerr, 0.0),
        fill=True,
        color="#CCCCCC",
        alpha=0.55,
        zorder=1,
    )

    devs = [0.15]
    if np.any(valid_t):
        devs.append(float(np.max(np.abs(unf_ratio[valid_t] - 1.0) + unf_rerr[valid_t])))

    if prior_label != target_label:
        ax_top.stairs(
            prior_reg_diff,
            edges,
            color=COLORS[1],
            linestyle="--",
            linewidth=1.6,
            label=rf"$A_c\cdot${prior_label} ($\chi^2$/ndof={chi2_prior:.2f}/{ndof})",
            zorder=2,
        )
        y_peak = max(y_peak, float(np.max(prior_reg_diff)) if prior_reg_diff.size else 0.0)
        prior_ratio = np.full_like(prior_reg_diff, np.nan, dtype=np.float64)
        prior_ratio[valid_t] = prior_reg_diff[valid_t] / target_reg_diff[valid_t]
        ax_bot.stairs(prior_ratio, edges, color=COLORS[1], linestyle="--", linewidth=1.4, zorder=2)
        if np.any(valid_t):
            devs.append(float(np.max(np.abs(prior_ratio[valid_t] - 1.0))))

    for idx, (label, sigma_bin) in enumerate(extra_preds):
        color = COLORS[(idx + 2) % len(COLORS)]
        ext_reg = res.add_smear @ sigma_bin
        chi2_ext, _ = compute_chi2(res.unfold, ext_reg, res.unfold_cov)
        ext_diff = ext_reg * unit_scale
        ax_top.stairs(
            ext_diff,
            edges,
            color=color,
            linestyle="-.",
            linewidth=1.6,
            label=rf"$A_c\cdot${label} ($\chi^2$/ndof={chi2_ext:.2f}/{ndof})",
            zorder=2,
        )
        y_peak = max(y_peak, float(np.max(ext_diff)) if ext_diff.size else 0.0)
        ext_ratio = np.full_like(ext_diff, np.nan, dtype=np.float64)
        ext_ratio[valid_t] = ext_diff[valid_t] / target_reg_diff[valid_t]
        ax_bot.stairs(ext_ratio, edges, color=color, linestyle="-.", linewidth=1.4, zorder=2)
        if np.any(valid_t):
            devs.append(float(np.max(np.abs(ext_ratio[valid_t] - 1.0))))

    ax_bot.errorbar(
        centers,
        unf_ratio,
        yerr=unf_rerr,
        fmt="o",
        color="#111111",
        markersize=3.8,
        elinewidth=1.1,
        capsize=1.5,
        zorder=4,
    )

    ax_top.set_xlim(float(edges[0]), float(edges[-1]))
    ax_top.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    ax_top.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_ylabel(format_xsec_ylabel(xlabel, per_nucleon=per_nucleon), fontsize=LABEL_SIZE + 3, loc="top")
    legend_title = INTERACTION_LABEL if prior_label == target_label else f"{INTERACTION_LABEL}\nPrior: {prior_label}"
    ax_top.legend(
        loc=legend_loc,
        title=legend_title,
        title_fontsize=LEGEND_SIZE - 2,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE - 3,
        handlelength=1.8,
    )

    half_span = min(1.2 * max(devs), 1.0)
    ax_bot.set_ylim(max(0.0, 1.0 - half_span), 1.0 + half_span)
    ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    ax_bot.set_ylabel(r"Ratio to" + "\n" + r"$A_c\cdot$Truth", fontsize=10, loc="center")
    _apply_var_xaxis(ax_bot, det.var_key, xlabel, edges)
    fig.align_ylabels([ax_top, ax_bot])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)
    return chi2_target, chi2_prior, ndof


# Draw 800x800 two-panel PDF comparing MC truth before and after applying Ac regularization.
def draw_before_after_ac(
    det: DetectorModel,
    res: WienerSVDResult,
    mc_preds: list[tuple[str, np.ndarray]],
    out_pdf: Path,
    per_nucleon: bool = False,
    gen_label: str = "GENIE Simulation",
) -> None:
    """Save before-vs-after Ac regularization comparison for MC with After/Before ratio subplot."""
    spec = PLOT_SPEC_MAP[det.var_key]
    _col, _title, xlabel, _bin_suffix, _nbins, _xmin, _xmax, legend_loc, ymax_scale, _fold = spec
    xsec_exp = VAR_XSEC_EXP[det.var_key]
    unit_scale = (10.0 ** (-xsec_exp)) / det.bin_widths
    edges = det.edges

    fig, ax_top, ax_bot = _style_two_panel()
    ax_bot.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    ax_bot.grid(axis="y", linestyle=":", color="#888888", alpha=0.4)

    y_peak = 0.0
    max_dev = 0.0
    for idx, (label, sigma_bin) in enumerate(mc_preds):
        color = COLORS[idx % len(COLORS)]
        true_diff = sigma_bin * unit_scale
        reg_diff = (res.add_smear @ sigma_bin) * unit_scale
        ax_top.stairs(
            true_diff,
            edges,
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label=rf"{label} (Before $A_c$)",
            zorder=2,
        )
        ax_top.stairs(
            reg_diff,
            edges,
            color=color,
            linestyle="-",
            linewidth=1.9,
            label=rf"{label} (After $A_c$)",
            zorder=3,
        )
        y_peak = max(
            y_peak,
            float(np.max(true_diff)) if true_diff.size else 0.0,
            float(np.max(reg_diff)) if reg_diff.size else 0.0,
        )

        valid = true_diff > 0.0
        ratio = np.full_like(reg_diff, np.nan, dtype=np.float64)
        ratio[valid] = reg_diff[valid] / true_diff[valid]
        ax_bot.stairs(ratio, edges, color=color, linestyle="-", linewidth=1.6, zorder=3)
        finite = np.isfinite(ratio)
        if np.any(finite):
            max_dev = max(max_dev, float(np.max(np.abs(ratio[finite] - 1.0))))

    ax_top.set_xlim(float(edges[0]), float(edges[-1]))
    ax_top.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    ax_top.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_ylabel(format_xsec_ylabel(xlabel, per_nucleon=per_nucleon), fontsize=LABEL_SIZE + 3, loc="top")
    ax_top.legend(
        loc=legend_loc,
        title=INTERACTION_LABEL,
        title_fontsize=LEGEND_SIZE - 2,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE - 3,
        handlelength=1.8,
    )

    half_span = min(max(1.25 * max_dev, 0.15), 1.5)
    ax_bot.set_ylim(max(0.0, 1.0 - half_span), 1.0 + half_span)
    ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    ax_bot.set_ylabel(r"After $A_c$ /" + "\n" + r"Before $A_c$", fontsize=10, loc="center")
    _apply_var_xaxis(ax_bot, det.var_key, xlabel, edges)
    fig.align_ylabels([ax_top, ax_bot])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# Draw 800x600 physical-coordinate 2D heatmap of Ac mapping True (x) to Regularized (y).
def draw_true_vs_reg_2d(
    det: DetectorModel,
    add_smear: np.ndarray,
    out_pdf: Path,
    gen_label: str = "GENIE Simulation",
) -> None:
    """Render annotated 2D pcolormesh heatmap of Ac on physical bin edges."""
    spec = PLOT_SPEC_MAP[det.var_key]
    xlabel = spec[2]
    edges = det.edges
    centers = 0.5 * (edges[:-1] + edges[1:])
    span = float(edges[-1] - edges[0])
    n = add_smear.shape[0]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.14, right=0.87, bottom=0.14, top=0.90)
    vmin = min(-0.5, float(np.min(add_smear)))
    vmax = max(1.0, float(np.max(add_smear)))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    mesh = ax.pcolormesh(
        edges,
        edges,
        add_smear,
        cmap="coolwarm",
        norm=norm,
        shading="flat",
        edgecolors="#FFFFFF",
        linewidth=0.4,
    )
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(r"$A_c$", fontsize=LABEL_SIZE)

    min_frac = float(np.min(np.diff(edges)) / span) if span > 0.0 else 1.0
    txt_size = 5.5 if min_frac < 0.06 else (6.5 if min_frac < 0.09 else 7.5)
    for i in range(n):
        for j in range(n):
            val = float(add_smear[i, j])
            if abs(val) < 0.01:
                continue
            txt_color = "#FFFFFF" if abs(val) > 0.55 else "#111111"
            ax.text(
                float(centers[j]),
                float(centers[i]),
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=txt_size,
                color=txt_color,
            )

    _apply_panel_ticks(ax)
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_ylim(float(edges[0]), float(edges[-1]))
    if det.var_key in {"delta_phi_T", "delta_alpha_T"}:
        ax.set_xticks(TKI_ANGLE_TICKS)
        ax.set_xticklabels(TKI_ANGLE_LABELS)
        ax.set_yticks(TKI_ANGLE_TICKS)
        ax.set_yticklabels(TKI_ANGLE_LABELS)
    ax.set_xlabel(f"True {xlabel}", fontsize=LABEL_SIZE, loc="right")
    ax.set_ylabel(f"Regularized {xlabel}", fontsize=LABEL_SIZE, loc="top")
    ax.set_title(r"$A_c$", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# Draw 800x600 diagnostic PDF of Wiener filter weights vs SVD mode index.
def draw_wiener_filter(
    det: DetectorModel,
    wf: np.ndarray,
    out_pdf: Path,
    gen_label: str = "GENIE Simulation",
) -> None:
    """Plot Wiener filter factors W_F for each SVD mode."""
    title = PLOT_SPEC_MAP[det.var_key][1]
    modes = np.arange(1, wf.size + 1)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(
        left=PAD_MARGINS["left"],
        right=1.0 - PAD_MARGINS["right"],
        bottom=PAD_MARGINS["bottom"],
        top=1.0 - PAD_MARGINS["top"],
    )
    _apply_panel_ticks(ax)
    ax.plot(modes, wf, "o-", color=COLORS[0], linewidth=1.8, markersize=5.0)
    ax.set_xticks(modes)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(axis="y", linestyle=":", color="#888888", alpha=0.5)
    ax.set_xlabel("SVD Mode Index", fontsize=LABEL_SIZE, loc="right")
    ax.set_ylabel("Wiener Filter Factor", fontsize=LABEL_SIZE, loc="top")
    ax.set_title(f"Wiener Filter ({title})", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# Draw 800x800 two-panel overlay comparing Private GENIE against arXiv GENIE AR23 (no data).
def draw_private_vs_arxiv(
    det: DetectorModel,
    private_bin: np.ndarray,
    private_err_bin: np.ndarray,
    arxiv_bin: np.ndarray,
    private_label: str,
    arxiv_label: str,
    out_pdf: Path,
    per_nucleon: bool = False,
    gen_label: str = "GENIE Simulation",
) -> None:
    """Save 800x800 two-panel GENIE-only overlay PDF with Private / arXiv bottom ratio panel."""
    spec = PLOT_SPEC_MAP[det.var_key]
    _col, _title, xlabel, _bin_suffix, _nbins, _xmin, _xmax, legend_loc, ymax_scale, _fold = spec
    xsec_exp = VAR_XSEC_EXP[det.var_key]
    unit_scale = (10.0 ** (-xsec_exp)) / det.bin_widths
    edges = det.edges
    centers = 0.5 * (edges[:-1] + edges[1:])

    priv_diff = private_bin * unit_scale
    priv_err = private_err_bin * unit_scale
    arxiv_diff = arxiv_bin * unit_scale

    fig, ax_top, ax_bot = _style_two_panel()
    ax_top.stairs(
        priv_diff,
        edges,
        color=COLORS[0],
        linestyle="-",
        linewidth=1.9,
        label=private_label,
        zorder=4,
    )
    ax_top.errorbar(
        centers,
        priv_diff,
        yerr=priv_err,
        fmt="none",
        ecolor=COLORS[0],
        elinewidth=1.2,
        capsize=0,
        zorder=4,
    )
    ax_top.stairs(
        arxiv_diff,
        edges,
        color=COLORS[1],
        linestyle="--",
        linewidth=1.9,
        label=arxiv_label,
        zorder=3,
    )

    y_peak = max(
        float(np.max(priv_diff + priv_err)) if priv_diff.size else 0.0,
        float(np.max(arxiv_diff)) if arxiv_diff.size else 0.0,
    )
    ax_top.set_xlim(float(edges[0]), float(edges[-1]))
    ax_top.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    ax_top.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_ylabel(format_xsec_ylabel(xlabel, per_nucleon=per_nucleon), fontsize=LABEL_SIZE + 3, loc="top")
    ax_top.legend(
        loc=legend_loc,
        title=INTERACTION_LABEL,
        title_fontsize=LEGEND_SIZE - 2,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE - 3,
        handlelength=1.8,
    )

    valid = arxiv_diff > 0.0
    ratio = np.full_like(priv_diff, np.nan, dtype=np.float64)
    rerr = np.full_like(priv_diff, np.nan, dtype=np.float64)
    ratio[valid] = priv_diff[valid] / arxiv_diff[valid]
    rerr[valid] = priv_err[valid] / arxiv_diff[valid]

    ax_bot.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    ax_bot.grid(axis="y", linestyle=":", color="#888888", alpha=0.4)
    ax_bot.stairs(ratio, edges, color=COLORS[0], linestyle="-", linewidth=1.7, zorder=3)
    ax_bot.errorbar(
        centers[valid],
        ratio[valid],
        yerr=rerr[valid],
        fmt="none",
        ecolor=COLORS[0],
        elinewidth=1.1,
        capsize=0,
        zorder=3,
    )

    max_dev = 0.0
    if np.any(valid):
        max_dev = float(np.max(np.abs(ratio[valid] - 1.0) + rerr[valid]))
    half_span = min(max(1.25 * max_dev, 0.15), 1.5)
    ax_bot.set_ylim(max(0.0, 1.0 - half_span), 1.0 + half_span)
    ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    ax_bot.set_ylabel("Private /\narXiv", fontsize=10, loc="center")
    _apply_var_xaxis(ax_bot, det.var_key, xlabel, edges)
    fig.align_ylabels([ax_top, ax_bot])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# Draw 800x800 two-panel PDF overlaying Private before Ac, Private after Ac, and arXiv GENIE.
def draw_before_after_with_arxiv(
    det: DetectorModel,
    target_bin: np.ndarray,
    target_reg: np.ndarray,
    target_reg_err: np.ndarray,
    arxiv_reg: np.ndarray,
    target_label: str,
    arxiv_label: str,
    out_pdf: Path,
    per_nucleon: bool = False,
    gen_label: str = "GENIE Simulation",
) -> None:
    """Save 800x800 overlay comparing Before Ac, After Ac, and paper GENIE AR23 with Ratio to Paper."""
    spec = PLOT_SPEC_MAP[det.var_key]
    _col, _title, xlabel, _bin_suffix, _nbins, _xmin, _xmax, legend_loc, ymax_scale, _fold = spec
    xsec_exp = VAR_XSEC_EXP[det.var_key]
    unit_scale = (10.0 ** (-xsec_exp)) / det.bin_widths
    edges = det.edges
    centers = 0.5 * (edges[:-1] + edges[1:])

    before_diff = target_bin * unit_scale
    after_diff = target_reg * unit_scale
    after_err = target_reg_err * unit_scale
    arxiv_diff = arxiv_reg * unit_scale

    fig, ax_top, ax_bot = _style_two_panel()
    ax_top.stairs(
        before_diff,
        edges,
        color=COLORS[0],
        linestyle="--",
        linewidth=1.6,
        alpha=0.85,
        label=rf"{target_label} (Before $A_c$)",
        zorder=2,
    )
    ax_top.stairs(
        after_diff,
        edges,
        color=COLORS[0],
        linestyle="-",
        linewidth=2.0,
        label=rf"{target_label} (After $A_c$)",
        zorder=4,
    )
    ax_top.errorbar(
        centers,
        after_diff,
        yerr=after_err,
        fmt="none",
        ecolor=COLORS[0],
        elinewidth=1.2,
        capsize=0,
        zorder=4,
    )
    ax_top.stairs(
        arxiv_diff,
        edges,
        color=COLORS[1],
        linestyle="-.",
        linewidth=1.9,
        label=arxiv_label,
        zorder=3,
    )

    y_peak = max(
        float(np.max(before_diff)) if before_diff.size else 0.0,
        float(np.max(after_diff + after_err)) if after_diff.size else 0.0,
        float(np.max(arxiv_diff)) if arxiv_diff.size else 0.0,
    )
    ax_top.set_xlim(float(edges[0]), float(edges[-1]))
    ax_top.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    ax_top.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    ax_top.set_ylabel(format_xsec_ylabel(xlabel, per_nucleon=per_nucleon), fontsize=LABEL_SIZE + 3, loc="top")
    ax_top.legend(
        loc=legend_loc,
        title=INTERACTION_LABEL,
        title_fontsize=LEGEND_SIZE - 2,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE - 3,
        handlelength=1.8,
    )

    valid = arxiv_diff > 0.0
    before_ratio = np.full_like(before_diff, np.nan, dtype=np.float64)
    after_ratio = np.full_like(after_diff, np.nan, dtype=np.float64)
    after_rerr = np.full_like(after_diff, np.nan, dtype=np.float64)
    before_ratio[valid] = before_diff[valid] / arxiv_diff[valid]
    after_ratio[valid] = after_diff[valid] / arxiv_diff[valid]
    after_rerr[valid] = after_err[valid] / arxiv_diff[valid]

    ax_bot.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)
    ax_bot.grid(axis="y", linestyle=":", color="#888888", alpha=0.4)
    ax_bot.stairs(before_ratio, edges, color=COLORS[0], linestyle="--", linewidth=1.5, alpha=0.85, zorder=2)
    ax_bot.stairs(after_ratio, edges, color=COLORS[0], linestyle="-", linewidth=1.7, zorder=3)
    ax_bot.errorbar(
        centers[valid],
        after_ratio[valid],
        yerr=after_rerr[valid],
        fmt="none",
        ecolor=COLORS[0],
        elinewidth=1.1,
        capsize=0,
        zorder=3,
    )

    max_dev = 0.0
    if np.any(valid):
        max_dev = max(
            float(np.max(np.abs(before_ratio[valid] - 1.0))),
            float(np.max(np.abs(after_ratio[valid] - 1.0) + after_rerr[valid])),
        )
    half_span = min(max(1.25 * max_dev, 0.15), 1.5)
    ax_bot.set_ylim(max(0.0, 1.0 - half_span), 1.0 + half_span)
    ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    ax_bot.set_ylabel("Ratio to\nPaper", fontsize=10, loc="center")
    _apply_var_xaxis(ax_bot, det.var_key, xlabel, edges)
    fig.align_ylabels([ax_top, ax_bot])

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


# Execute Wiener-SVD unfolding and save all requested PDFs for one (prior -> target) direction.
def run_unfolding_direction(
    det_models: list[DetectorModel],
    prior_label: str,
    prior_df: pd.DataFrame,
    target_label: str,
    target_df: pd.DataFrame,
    extra_samples: list[tuple[str, pd.DataFrame]],
    out_dir: Path,
    c_type: int,
    norm_type: float,
    per_nucleon: bool = False,
    n_files: int = 1,
    no_diagnostics: bool = False,
    gen_label: str = "GENIE Simulation",
    det_path: Path = DEFAULT_DETECTOR_FILE,
) -> list[Path]:
    """Fold target truth through R, unfold with prior signal, log chi2/pull metrics, and save PDFs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    print(f"[UNFOLD] prior='{prior_label}' | target='{target_label}' -> {out_dir}")

    for det in det_models:
        prior_bin, _ = sample_per_bin_xsec(prior_df, det.var_key, det.edges, per_nucleon=per_nucleon, n_files=n_files)
        target_bin, target_err = sample_per_bin_xsec(
            target_df, det.var_key, det.edges, per_nucleon=per_nucleon, n_files=n_files
        )
        extra_preds = [
            (lbl, sample_per_bin_xsec(df, det.var_key, det.edges, per_nucleon=per_nucleon, n_files=n_files)[0])
            for lbl, df in extra_samples
        ]
        res = unfold_mc_pair(det, prior_bin, target_bin, c_type=c_type, norm_type=norm_type)

        unf_pdf = out_dir / f"{det.var_key}_unfolded.pdf"
        chi2_target, chi2_prior, ndof = draw_unfolded_overlay(
            det,
            res,
            prior_label,
            prior_bin,
            target_label,
            target_bin,
            extra_preds,
            unf_pdf,
            per_nucleon=per_nucleon,
            gen_label=gen_label,
        )
        unf_err = np.sqrt(np.maximum(np.diag(res.unfold_cov), 1e-300))
        target_reg = res.add_smear @ target_bin
        max_pull = float(np.max(np.abs(res.unfold - target_reg) / unf_err))
        print(
            f"  - {det.var_key:16s} | chi2_target={chi2_target:.4f}/{ndof} | "
            f"chi2_vs_prior={chi2_prior:.4f}/{ndof} | max_pull={max_pull:.4f}"
        )

        ba_ac_pdf = out_dir / f"{det.var_key}_before_after_ac.pdf"
        true_reg_pdf = out_dir / f"{det.var_key}_true_vs_reg.pdf"

        mc_preds: list[tuple[str, np.ndarray]] = [(target_label, target_bin)]
        if prior_label != target_label:
            mc_preds.append((prior_label, prior_bin))
        mc_preds.extend(extra_preds)
        draw_before_after_ac(det, res, mc_preds, ba_ac_pdf, per_nucleon=per_nucleon, gen_label=gen_label)
        draw_true_vs_reg_2d(det, res.add_smear, true_reg_pdf, gen_label=gen_label)
        written.extend([unf_pdf, ba_ac_pdf, true_reg_pdf])

        arxiv_true, ac_arxiv = load_arxiv_genie_ref(det_path, det.var_key)
        arxiv_true_pdf = out_dir / f"{det.var_key}_private_vs_arxiv_true.pdf"
        draw_private_vs_arxiv(
            det,
            target_bin,
            target_err,
            arxiv_true,
            f"{target_label} (True)",
            f"{ARXIV_GENIE_LABEL} (True)",
            arxiv_true_pdf,
            per_nucleon=per_nucleon,
            gen_label=gen_label,
        )

        target_reg_err = np.sqrt(
            np.maximum(np.diag(res.add_smear @ np.diag(target_err ** 2) @ res.add_smear.T), 0.0)
        )
        arxiv_reg = ac_arxiv @ arxiv_true
        chi2_arxiv, ndof_arxiv = compute_chi2(target_reg, arxiv_reg, res.unfold_cov)
        print(f"    [ARXIV] {det.var_key:16s} | chi2_reg={chi2_arxiv:.4f}/{ndof_arxiv}")
        arxiv_reg_pdf = out_dir / f"{det.var_key}_private_vs_arxiv_reg.pdf"
        draw_private_vs_arxiv(
            det,
            target_reg,
            target_reg_err,
            arxiv_reg,
            rf"{target_label} (After $A_c$)",
            rf"{ARXIV_GENIE_LABEL} (After $A_c$)",
            arxiv_reg_pdf,
            per_nucleon=per_nucleon,
            gen_label=gen_label,
        )
        arxiv_with_ba_pdf = out_dir / f"{det.var_key}_before_after_with_arxiv.pdf"
        draw_before_after_with_arxiv(
            det,
            target_bin,
            target_reg,
            target_reg_err,
            arxiv_reg,
            target_label,
            ARXIV_GENIE_LABEL,
            arxiv_with_ba_pdf,
            per_nucleon=per_nucleon,
            gen_label=gen_label,
        )
        written.extend([arxiv_true_pdf, arxiv_reg_pdf, arxiv_with_ba_pdf])

        if not no_diagnostics:
            wf_pdf = out_dir / f"{det.var_key}_wf.pdf"
            draw_wiener_filter(det, res.wf, wf_pdf, gen_label=gen_label)
            written.append(wf_pdf)

    return written


# Resolve unfolding output directory under output/<label>/unfold_tki/ or input folder.
def resolve_out_dir(raw: str | Path | None, first_input: str | Path | None = None) -> Path:
    """Return destination directory for unfolding outputs."""
    if raw is None:
        if first_input is not None:
            p = Path(first_input)
            if p.suffix.lower() == ".parquet":
                return p.resolve().parent / "unfold_tki"
            stem = p.name.replace(".flat.root", "").replace(".root", "")
            return DEFAULT_OUT_DIR / f"{stem}_selected" / "unfold_tki"
        return DEFAULT_OUT_DIR / "unfold_tki"
    out = Path(raw)
    if not out.is_absolute() and len(out.parts) == 1:
        return DEFAULT_OUT_DIR / out / "unfold_tki"
    return out


# Infer a readable GENIE/GiBUU sample label (including version and tune) from a file path.
def infer_sample_label(path: Path) -> str:
    """Build a human-readable legend label from generator/version/tune tokens in path."""
    text = f"{path.parent.name} {path.stem}"
    low = text.lower()
    if "genie" in low:
        parts = ["Private GENIE"]
        ver_m = re.search(r"v(\d+)_(\d+)_(\d+)", text)
        if ver_m:
            parts.append(f"v{ver_m.group(1)}.{ver_m.group(2)}.{ver_m.group(3)}")
        tune_m = re.search(r"(AR\d+_[0-9A-Za-z_]+)", text)
        if tune_m:
            tune = re.sub(r"_\d{6}$", "", tune_m.group(1))
            parts.append(tune)
        return " ".join(parts)
    if "gibuu" in low:
        return f"Private GiBUU {path.stem}"
    return f"Private {path.stem}"


# Run Wiener-SVD unfolding directly on an in-memory PyFlatAna DataFrame.
def unfold_dataframe(
    df: pd.DataFrame,
    out_dir: str | Path,
    sample_label: str,
    detector_file: str | Path = DEFAULT_DETECTOR_FILE,
    var_keys: Sequence[str] | None = None,
    c_type: int = 2,
    norm_type: float = 0.0,
    per_nucleon: bool = False,
    n_files: int = 1,
    no_diagnostics: bool = False,
) -> list[Path]:
    """Unfold an in-memory selected DataFrame and save unfolding/comparison PDFs to out_dir."""
    det_path = Path(detector_file)
    keys = list(var_keys) if var_keys is not None else list(RELEASE_VAR_MAP)
    det_models = [load_detector_model(det_path, key) for key in keys]
    gen_label = infer_generator_label(sample_label) or "GENIE Simulation"
    return run_unfolding_direction(
        det_models,
        sample_label,
        df,
        sample_label,
        df,
        [],
        out_dir=Path(out_dir),
        c_type=c_type,
        norm_type=norm_type,
        per_nucleon=per_nucleon,
        n_files=n_files,
        no_diagnostics=no_diagnostics,
        gen_label=gen_label,
        det_path=det_path,
    )


# Load a labeled flatrootfiles sample from either a Parquet DataFrame or a raw .flat.root file.
def _load_labeled_sample(parser: argparse.ArgumentParser, item: list[str], flag_name: str) -> tuple[str, pd.DataFrame]:
    """Validate FILE [LABEL...] argument and load DataFrame from .parquet or .flat.root."""
    if not item:
        parser.error(f"{flag_name} requires at least a FILE path.")
    p = Path(item[0])
    if not p.is_file():
        raise FileNotFoundError(f"Input sample file not found: {p}")
    label = " ".join(item[1:]) if len(item) >= 2 else infer_sample_label(p)
    if p.suffix == ".parquet":
        return label, pd.read_parquet(p)
    if p.suffix == ".root":
        return label, FlatAnalyzer().run([p])
    raise ValueError(f"Unsupported input format for {p} (expected .parquet or .root).")


# Define CLI flags for flatrootfiles-only Wiener-SVD unfolding with SBND detector response.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wiener-SVD unfolding using flatrootfiles samples and detector (R, cov_syst) only."
    )
    parser.add_argument(
        "--detector-file",
        "--data-release",
        dest="detector_file",
        default=str(DEFAULT_DETECTOR_FILE),
        metavar="ROOT",
        help="Detector ROOT file supplying ONLY response, cov_syst, binning, and meta_xsec_unit.",
    )
    parser.add_argument(
        "--vars",
        nargs="+",
        choices=tuple(RELEASE_VAR_MAP.keys()),
        default=None,
        metavar="VAR",
        help="Subset of variables to unfold (default: all 7 variables).",
    )
    parser.add_argument(
        "--tki-only",
        action="store_true",
        help="Shortcut to run only the 3 TKI variables (delta_p_T, delta_phi_T, delta_alpha_T).",
    )
    parser.add_argument(
        "-i", "--input",
        action="append",
        nargs="+",
        metavar="FILE [LABEL...]",
        help="Input sample (.parquet or .flat.root) and optional legend label (repeatable; first is primary if --prior is omitted).",
    )
    parser.add_argument(
        "--prior",
        nargs="+",
        default=None,
        metavar="FILE [LABEL...]",
        help="Optional explicit prior sample (.parquet or .flat.root) for two-sample unfolding.",
    )
    parser.add_argument(
        "--target",
        nargs="+",
        default=None,
        metavar="FILE [LABEL...]",
        help="Optional target sample (.parquet or .flat.root) to fold and unfold (default: same as primary/prior).",
    )
    parser.add_argument(
        "--bidirectional",
        action="store_true",
        help="Also run the reverse direction (--target as prior, --prior as target).",
    )
    parser.add_argument(
        "-o", "--out",
        default=None,
        metavar="DIR",
        help="Output label under output/<label>/unfold_tki/ or explicit path (default: <input_dir>/unfold_tki for Parquet).",
    )
    parser.add_argument(
        "--c-type",
        type=int,
        default=2,
        choices=(0, 1, 2, 3),
        help="Regularization matrix type (default: 2, second derivative).",
    )
    parser.add_argument(
        "--norm-type",
        type=float,
        default=0.0,
        help="Signal normalization exponent in C (default: 0.0).",
    )
    parser.add_argument(
        "--per-nucleon",
        action="store_true",
        help="Use per-nucleon cross section scaling instead of per target nucleus (Ar).",
    )
    parser.add_argument(
        "--n-files",
        type=int,
        default=1,
        help="Optional extra divisor for sample scale_factor (default: 1).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Skip generating Wiener filter diagnostic PDFs.",
    )
    return parser


# Run Wiener-SVD unfolding for the requested flatrootfiles sample pair(s).
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.bidirectional and not args.target:
        parser.error("--bidirectional requires --target to be specified.")

    first_input = args.prior[0] if args.prior else (args.input[0][0] if args.input else None)
    out_dir = resolve_out_dir(args.out, first_input=first_input)
    det_path = Path(args.detector_file)
    log_path = out_dir / "unfold_tki.log"
    selected_keys = list(args.vars) if args.vars else (list(TKI_RELEASE_MAP) if args.tki_only else list(RELEASE_VAR_MAP))

    with tee_stdout(log_path):
        print(f"[DETECTOR] {det_path.resolve()}")
        det_models = [load_detector_model(det_path, key) for key in selected_keys]

        extra_samples: list[tuple[str, pd.DataFrame]] = []
        if args.prior:
            print(f"[INPUT] prior: {Path(args.prior[0]).resolve()}")
            prior_label, prior_df = _load_labeled_sample(parser, args.prior, "--prior")
            if args.input:
                for item in args.input:
                    print(f"[INPUT] extra: {Path(item[0]).resolve()}")
                    extra_samples.append(_load_labeled_sample(parser, item, "-i/--input"))
        elif args.input:
            print(f"[INPUT] primary: {Path(args.input[0][0]).resolve()}")
            prior_label, prior_df = _load_labeled_sample(parser, args.input[0], "-i/--input")
            for item in args.input[1:]:
                print(f"[INPUT] extra: {Path(item[0]).resolve()}")
                extra_samples.append(_load_labeled_sample(parser, item, "-i/--input"))
        else:
            parser.error("Specify -i/--input FILE [LABEL...] (or --prior).")

        if args.target:
            print(f"[INPUT] target: {Path(args.target[0]).resolve()}")
            target_label, target_df = _load_labeled_sample(parser, args.target, "--target")
        else:
            target_label, target_df = prior_label, prior_df

        all_labels = " ".join([prior_label, target_label, *(lbl for lbl, _ in extra_samples)])
        gen_label = infer_generator_label(all_labels) or "GENIE Simulation"

        written = run_unfolding_direction(
            det_models,
            prior_label,
            prior_df,
            target_label,
            target_df,
            extra_samples,
            out_dir=out_dir,
            c_type=args.c_type,
            norm_type=args.norm_type,
            per_nucleon=args.per_nucleon,
            n_files=args.n_files,
            no_diagnostics=args.no_diagnostics,
            gen_label=gen_label,
            det_path=det_path,
        )

        if args.bidirectional:
            rev_dir = out_dir / f"{_slugify(target_label)}__to__{_slugify(prior_label)}"
            written.extend(
                run_unfolding_direction(
                    det_models,
                    target_label,
                    target_df,
                    prior_label,
                    prior_df,
                    extra_samples,
                    out_dir=rev_dir,
                    c_type=args.c_type,
                    norm_type=args.norm_type,
                    per_nucleon=args.per_nucleon,
                    n_files=args.n_files,
                    no_diagnostics=args.no_diagnostics,
                    gen_label=gen_label,
                    det_path=det_path,
                )
            )

        print(f"[DONE] Saved {len(written)} PDFs to {out_dir.resolve()}")
        print(f"[LOG] {log_path.resolve()}")


if __name__ == "__main__":
    main()
