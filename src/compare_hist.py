"""Multi-sample overlay PDF plotter with bottom ratio/diff subplot for PyFlatAna Parquet files.

Compares two or more selected Parquet DataFrames using the same styling, binning,
and differential cross-section conventions as stack_hist.py:
  - TKI variables (delta_p_T, delta_phi_T, delta_alpha_T): variable-width bins,
    d(sigma)/dX [cm^2 / unit / Ar] with power-of-10 shown top-left
  - Other kinematics: event-area normalized (or weighted entries with --no-norm)
  - Shared-x bottom subplot comparing each sample against the first (ratio/diff/none)
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from stack_hist import (
    CUSTOM_BIN_EDGES,
    DEFAULT_OUT_DIR,
    FIGSIZE,
    FIGSIZE_SUBPLOT,
    HEADER_SIZE,
    INTERACTION_LABEL,
    LABEL_SIZE,
    LEGEND_SIZE,
    PAD_MARGINS,
    PHI_TICK_LABELS,
    PHI_TICKS,
    PLOT_SPEC_MAP,
    PLOT_SPECS,
    PlotSpec,
    TICK_LABEL_PAD,
    TICK_SIZE,
    TKI_ANGLE_LABELS,
    TKI_ANGLE_TICKS,
    TKI_XSEC_EXP,
    TKI_XSEC_VARS,
    format_generator_title,
    format_xsec_ylabel,
    infer_generator_label,
    tee_stdout,
)

COLORS: tuple[str, ...] = ("#0033CC", "#CC1111", "#008844", "#CC7700", "#7733AA", "#0088AA")
TKI_VARS_ORDER: tuple[str, ...] = ("delta_p_T", "delta_phi_T", "delta_alpha_T")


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


# Create a 2x1 FIGSIZE_SUBPLOT figure with shared x-axis for overlay and bottom comparison panels.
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


# Compute histogram bin edges, centers, scaled values, and statistical errors for one DataFrame.
def _compute_hist_series(
    df: pd.DataFrame,
    spec: PlotSpec,
    normalize: bool,
    xsec: bool,
    per_nucleon: bool,
    n_files: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (edges, centers, vals, errs) for one sample DataFrame and plot spec."""
    col, _title, _xlabel, _bin_suffix, nbins, xmin, xmax, _loc, _ys, fold_overflow = spec
    if col in CUSTOM_BIN_EDGES:
        edges = np.asarray(CUSTOM_BIN_EDGES[col], dtype=float)
    else:
        edges = np.linspace(xmin, xmax, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_widths = np.diff(edges)

    values = df[col].to_numpy(dtype=float)
    weights = df["weight"].to_numpy(dtype=float)
    valid = np.isfinite(values)
    values, weights = values[valid], weights[valid]

    xsec_exp = TKI_XSEC_EXP.get(col, -38)
    if xsec:
        scale_factor = df["scale_factor"].to_numpy(dtype=float)[valid]
        weights = weights * scale_factor * ((10.0 ** (-xsec_exp)) / max(1, n_files))
        if not per_nucleon:
            weights = weights * df["tgta"].to_numpy(dtype=float)[valid]
    if fold_overflow:
        values = np.clip(values, edges[0], edges[-1])

    tot_w, _ = np.histogram(values, bins=edges, weights=weights)
    tot_w2, _ = np.histogram(values, bins=edges, weights=weights * weights)
    tot_int = float(tot_w.sum())
    if xsec:
        scale = 1.0 / bin_widths
    else:
        scale = (1.0 / tot_int) if (normalize and tot_int > 0.0) else 1.0
    return edges, centers, tot_w * scale, np.sqrt(tot_w2) * scale


# Build a concise y-axis label and font size for the bottom ratio/diff panel.
def _subplot_ylabel(labels: list[str], mode: str) -> tuple[str, int]:
    """Extract the first differing token for 2-sample labels, else return generic 'Ratio'/'Diff'."""
    if len(labels) == 2:
        toks1 = [t.strip("()") for t in labels[0].split()]
        toks2 = [t.strip("()") for t in labels[1].split()]
        short1 = ""
        short2 = ""
        for t1, t2 in zip(toks1, toks2):
            if t1 != t2:
                short1, short2 = t1, t2
                break
        if not short1 and toks1 and toks2:
            short1, short2 = toks1[0], toks2[0]
        if short1 and short2 and len(short1) <= 12 and len(short2) <= 12:
            op = "/" if mode == "ratio" else "−"
            return f"{short2}\n{op} {short1}", 10
    return ("Ratio", 13) if mode == "ratio" else ("Diff", 13)


# Draw ratio (sample / ref) or difference (sample - ref) curves and errors on the bottom panel.
def _draw_bottom_panel(
    ax_bot: Axes,
    edges: np.ndarray,
    centers: np.ndarray,
    series: list[tuple[str, np.ndarray, np.ndarray]],
    mode: str,
) -> None:
    """Populate ax_bot with comparison curves relative to series[0]."""
    _, ref_vals, ref_errs = series[0]
    n_samples = len(series)
    ax_bot.grid(axis="y", linestyle=":", color="#888888", alpha=0.4)
    ax_bot.set_axisbelow(True)

    if mode == "ratio":
        ax_bot.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9)
        max_dev = 0.0
        ref_peak = float(np.max(ref_vals)) if ref_vals.size else 0.0
        pop_mask = ref_vals >= (0.01 * ref_peak) if ref_peak > 0.0 else (ref_vals > 0.0)
        for idx in range(1, n_samples):
            _, vals, errs = series[idx]
            color = COLORS[idx % len(COLORS)]
            valid_ref = ref_vals > 0.0
            ratio = np.full_like(vals, np.nan, dtype=float)
            rerr = np.full_like(vals, np.nan, dtype=float)
            ratio[valid_ref] = vals[valid_ref] / ref_vals[valid_ref]
            both_pos = valid_ref & (vals > 0.0)
            rerr[both_pos] = ratio[both_pos] * np.sqrt(
                (errs[both_pos] / vals[both_pos]) ** 2 + (ref_errs[both_pos] / ref_vals[both_pos]) ** 2
            )
            zero_num = valid_ref & (vals == 0.0)
            rerr[zero_num] = errs[zero_num] / ref_vals[zero_num]

            offset = 0.0 if n_samples < 3 else (((idx - 1) / max(1, n_samples - 2)) - 0.5) * 0.24 * np.diff(edges)
            ax_bot.stairs(ratio, edges, color=color, linestyle="-", linewidth=1.6)
            ax_bot.errorbar(centers + offset, ratio, yerr=rerr, fmt="none", ecolor=color, elinewidth=1.2, capsize=0)

            sel = np.isfinite(ratio) & pop_mask
            if not np.any(sel):
                sel = np.isfinite(ratio)
            if np.any(sel):
                max_dev = max(max_dev, float(np.max(np.abs(ratio[sel] - 1.0))))

        half_span = min(max(1.25 * max_dev, 0.15), 1.0)
        ax_bot.set_ylim(max(0.0, 1.0 - half_span), 1.0 + half_span)
        ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
    else:
        ax_bot.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        max_abs = 1e-6
        for idx in range(1, n_samples):
            _, vals, errs = series[idx]
            color = COLORS[idx % len(COLORS)]
            diff = vals - ref_vals
            derr = np.sqrt(errs * errs + ref_errs * ref_errs)
            offset = 0.0 if n_samples < 3 else (((idx - 1) / max(1, n_samples - 2)) - 0.5) * 0.24 * np.diff(edges)
            ax_bot.stairs(diff, edges, color=color, linestyle="-", linewidth=1.6)
            ax_bot.errorbar(centers + offset, diff, yerr=derr, fmt="none", ecolor=color, elinewidth=1.2, capsize=0)
            if diff.size:
                max_abs = max(max_abs, float(np.max(np.abs(diff))))
        half_span = 1.25 * max_abs
        ax_bot.set_ylim(-half_span, half_span)
        ax_bot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, symmetric=True))

    ylbl, ysize = _subplot_ylabel([lbl for lbl, _, _ in series], mode)
    ax_bot.set_ylabel(ylbl, fontsize=ysize, loc="center")


# Draw and save a single multi-sample overlay PDF (with optional bottom ratio/diff subplot).
def draw_compared_hist(
    loaded: list[tuple[str, pd.DataFrame]],
    spec: PlotSpec,
    out_pdf: Path,
    sample_label: str,
    gen_label: str,
    normalize: bool = True,
    xsec: bool = False,
    per_nucleon: bool = False,
    n_files: int = 1,
    subplot: str = "ratio",
) -> None:
    """Render one multi-sample overlay histogram from selected PyFlatAna DataFrames."""
    col, _title, xlabel, bin_suffix, _nbins, xmin, xmax, legend_loc, ymax_scale, _fold_overflow = spec
    use_subplot = subplot != "none" and len(loaded) >= 2
    if use_subplot:
        fig, ax_top, ax_bot = _style_two_panel()
    else:
        fig, ax_top = plt.subplots(figsize=FIGSIZE)
        fig.subplots_adjust(
            left=PAD_MARGINS["left"],
            right=1.0 - PAD_MARGINS["right"],
            bottom=PAD_MARGINS["bottom"],
            top=1.0 - PAD_MARGINS["top"],
        )
        _apply_panel_ticks(ax_top)
        ax_bot = None

    y_peak = 0.0
    edges = np.array([xmin, xmax], dtype=float)
    centers = np.array([0.5 * (xmin + xmax)], dtype=float)
    series: list[tuple[str, np.ndarray, np.ndarray]] = []
    n_samples = len(loaded)
    for idx, (label, df) in enumerate(loaded):
        edges, centers, vals, errs = _compute_hist_series(
            df,
            spec,
            normalize=normalize,
            xsec=xsec,
            per_nucleon=per_nucleon,
            n_files=n_files,
        )
        series.append((label, vals, errs))
        color = COLORS[idx % len(COLORS)]
        offset = 0.0 if n_samples < 3 else ((idx / (n_samples - 1)) - 0.5) * 0.24 * np.diff(edges)
        ax_top.stairs(vals, edges, color=color, linestyle="-", linewidth=1.8, label=label, zorder=3)
        ax_top.errorbar(centers + offset, vals, yerr=errs, fmt="none", ecolor=color, elinewidth=1.4, capsize=0, zorder=3)
        if vals.size:
            y_peak = max(y_peak, float(np.max(vals + errs)))

    xsec_exp = TKI_XSEC_EXP.get(col, -38)
    y_base = "Normalized Events" if normalize else "Entries"
    ax_top.set_xlim(xmin, xmax)
    ax_top.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    if gen_label:
        ax_top.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    if xsec:
        ax_top.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
        ax_top.set_ylabel(
            format_xsec_ylabel(xlabel, per_nucleon=per_nucleon),
            fontsize=LABEL_SIZE + 3,
            loc="top",
        )
    else:
        ax_top.set_ylabel(y_base + bin_suffix, fontsize=LABEL_SIZE, loc="top")

    tick_ax = ax_bot if ax_bot is not None else ax_top
    if ax_bot is not None:
        _draw_bottom_panel(ax_bot, edges, centers, series, subplot)
        ax_bot.set_xlim(xmin, xmax)
        fig.align_ylabels([ax_top, ax_bot])

    if col in {"muon_phi", "proton_phi"}:
        tick_ax.set_xticks(PHI_TICKS)
        tick_ax.set_xticklabels(PHI_TICK_LABELS)
    elif col in {"delta_phi_T", "delta_alpha_T"}:
        tick_ax.set_xticks(TKI_ANGLE_TICKS)
        tick_ax.set_xticklabels(TKI_ANGLE_LABELS)
    tick_ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, loc="right")

    ax_top.legend(
        loc=legend_loc,
        title=sample_label,
        title_fontsize=LEGEND_SIZE,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.8,
    )
    fig.savefig(out_pdf)
    plt.close(fig)


# Generate all requested multi-sample overlay PDFs from loaded Parquet DataFrames.
def plot_compared_dataframes(
    samples: list[tuple[str, pd.DataFrame, str]],
    out_dir: str | Path,
    sample_label: str = INTERACTION_LABEL,
    normalize: bool = True,
    var_keys: Sequence[str] | None = None,
    xsec: bool = True,
    per_nucleon: bool = False,
    n_files: int = 1,
    subplot: str = "ratio",
) -> list[Path]:
    """Save multi-sample overlay PDF histograms (TKI as d(sigma)/dX, kinematics normalized)."""
    if subplot not in {"ratio", "diff", "none"}:
        raise ValueError(f"Unsupported subplot mode: {subplot!r} (expected 'ratio', 'diff', or 'none').")
    if not samples:
        raise ValueError("At least one input Parquet DataFrame is required.")

    specs = [PLOT_SPEC_MAP[k] for k in var_keys] if var_keys is not None else list(PLOT_SPECS)
    gen_label = infer_generator_label(" ".join([sample_label, *(f"{lbl} {name}" for lbl, _, name in samples)]))
    loaded = [(label, df) for label, df, _name in samples]
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    summary_rows: list[tuple[PlotSpec, Path, bool]] = []
    for spec in specs:
        use_xsec = xsec and (spec[0] in TKI_XSEC_VARS)
        pdf_path = target / f"{spec[0]}.pdf"
        draw_compared_hist(
            loaded,
            spec,
            pdf_path,
            sample_label=sample_label,
            gen_label=gen_label,
            normalize=normalize,
            xsec=use_xsec,
            per_nucleon=per_nucleon,
            n_files=n_files,
            subplot=subplot,
        )
        written.append(pdf_path)
        summary_rows.append((spec, pdf_path, use_xsec))

    kin_mode = "normalized" if normalize else "unnormalized"
    sub_note = subplot if len(loaded) >= 2 else "none"
    if xsec:
        tgt_name = "nucleon" if per_nucleon else "Ar"
        mode = f"TKI: xsec / {tgt_name} (n_files={n_files}), kinematics: {kin_mode}, subplot={sub_note}"
    else:
        mode = f"{kin_mode}, subplot={sub_note}"
    fig_dim = FIGSIZE_SUBPLOT if (subplot != "none" and len(loaded) >= 2) else FIGSIZE
    w_px, h_px = int(fig_dim[0] * 100), int(fig_dim[1] * 100)
    print(f"[PLOTS] {len(written)} PDFs saved to {target.resolve()} ({mode}, {w_px}x{h_px})")
    for spec, pdf_path, is_xsec in summary_rows:
        col, title, _xlabel, bin_suffix, nbins, xmin, xmax, _loc, _ys, _fold_ovf = spec
        tag = "[xsec]" if is_xsec else ("[norm]" if normalize else "[entries]")
        bin_note = " (variable bins)" if col in CUSTOM_BIN_EDGES else bin_suffix
        print(f"  - {pdf_path.name:20s} {tag:9s} | {title:29s} | bins={nbins:2d} [{xmin:g}, {xmax:g}]{bin_note}")
    return written


# Resolve output folder path under output/<name>/ when a bare name or None is provided.
def resolve_out_dir(raw: str | Path | None) -> Path:
    """Return destination directory for comparison overlay PDFs."""
    if raw is None:
        return DEFAULT_OUT_DIR / "compare"
    out = Path(raw)
    if not out.is_absolute() and len(out.parts) == 1:
        return DEFAULT_OUT_DIR / out
    return out


# Define CLI flags for comparing two or more PyFlatAna Parquet DataFrames.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Overlay two or more PyFlatAna Parquet DataFrames with a bottom ratio/diff subplot."
    )
    parser.add_argument(
        "-i", "--input",
        action="append",
        nargs="+",
        required=True,
        metavar="FILE LABEL...",
        help="Input Parquet file followed by legend label (quotes optional for multi-word labels; repeatable).",
    )
    parser.add_argument(
        "-o", "--out",
        default=None,
        metavar="DIR",
        help="Output folder name under output/ or explicit path (default: output/compare).",
    )
    parser.add_argument(
        "--label",
        default=INTERACTION_LABEL,
        help="Legend header label.",
    )
    parser.add_argument(
        "--vars",
        nargs="+",
        choices=sorted(PLOT_SPEC_MAP.keys()),
        metavar="COL",
        help=f"Subset of DataFrame columns to plot (default: all {len(PLOT_SPECS)} variables).",
    )
    parser.add_argument(
        "--tki-only",
        action="store_true",
        help="Plot only the three TKI differential cross-section variables (delta_p_T, delta_phi_T, delta_alpha_T).",
    )
    parser.add_argument(
        "--subplot",
        choices=("ratio", "diff", "none"),
        default="ratio",
        help="Bottom comparison subplot for 2+ samples (default: ratio).",
    )
    parser.add_argument(
        "--no-norm",
        action="store_true",
        help="Disable normalization for non-xsec plots (draw weighted entries).",
    )
    parser.add_argument(
        "--xsec",
        action="store_true",
        dest="xsec",
        help="Plot TKI variables as d(sigma)/dX [cm^2 / unit / Ar] (default).",
    )
    parser.add_argument(
        "--no-xsec",
        action="store_false",
        dest="xsec",
        help="Disable differential cross-section scaling for TKI variables.",
    )
    parser.set_defaults(xsec=True)
    parser.add_argument(
        "--per-nucleon",
        action="store_true",
        help="Normalize --xsec per nucleon instead of per target nucleus (Ar).",
    )
    parser.add_argument(
        "--n-files",
        type=int,
        default=1,
        help="Optional extra divisor for --xsec (default: 1).",
    )
    return parser


# Parse CLI flags, load input Parquet files, and render comparison overlay PDFs.
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    out_dir = resolve_out_dir(args.out)
    log_path = out_dir / "compare_hist.log"
    var_keys: Sequence[str] | None = TKI_VARS_ORDER if args.tki_only else args.vars

    with tee_stdout(log_path):
        samples: list[tuple[str, pd.DataFrame, str]] = []
        print(f"[INPUT] samples={len(args.input)}")
        for item in args.input:
            if len(item) < 2:
                parser.error("-i/--input requires FILE and LABEL.")
            in_path = Path(item[0])
            label = " ".join(item[1:])
            print(f"  - {label}: {in_path.resolve()}")
            samples.append((label, pd.read_parquet(in_path), in_path.name))

        plot_compared_dataframes(
            samples,
            out_dir=out_dir,
            sample_label=args.label,
            normalize=not args.no_norm,
            var_keys=var_keys,
            xsec=args.xsec,
            per_nucleon=args.per_nucleon,
            n_files=args.n_files,
            subplot=args.subplot,
        )
        print(f"[LOG] {log_path.resolve()}")


if __name__ == "__main__":
    main()
