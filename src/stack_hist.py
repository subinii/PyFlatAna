"""Channel-stacked PDF plotter for PyFlatAna selected Parquet DataFrames.

Follows the styling and layout of Genproduction/hists/stack_hist.py (800x600 canvas,
borderless legend with channel fractions, black Total outline with statistical
error bars, and top-left title / top-right bold generator label).
"""

from __future__ import annotations

import argparse
from collections.abc import Generator, Sequence
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import sys
from typing import Literal, TextIO

import matplotlib

matplotlib.use("Agg")
from matplotlib.artist import Artist
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["mathtext.fontset"] = "dejavusans"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "output"


class _TeeStream:
    """Mirror writes simultaneously to multiple text streams."""

    # Initialize the tee stream with target writable text streams.
    def __init__(self, *streams: TextIO) -> None:
        self._streams = streams

    # Write data to all attached streams.
    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
        return len(data)

    # Flush all attached streams.
    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


# Context manager mirroring stdout to both the console and a UTF-8 log file.
@contextmanager
def tee_stdout(log_path: Path) -> Generator[None, None, None]:
    """Duplicate stdout to log_path while still printing to the terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        with redirect_stdout(_TeeStream(sys.stdout, log_file)):
            yield

# Plot style matching Genproduction/hists/lib/plot_config.py (800x600 at 100 dpi)
FIGSIZE = (8.0, 6.0)
FIGSIZE_SUBPLOT = (8.0, 8.0)
PAD_MARGINS = {
    "left": 0.16,
    "right": 0.03,
    "bottom": 0.13,
    "top": 0.10,
}
TICK_LABEL_PAD = 8.0
LEGEND_SIZE = 13
TICK_SIZE = 13
LABEL_SIZE = 15
HEADER_SIZE = 15
NOTE_SIZE = 10
INTERACTION_LABEL = r"$\nu_{\mu}-Ar$ CC Interaction"
GENIE_NOTE = "GENIE v3.4.0 AR23_20i_00_000"

STACK_CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("QE", "QE", "#2B6CB0"),
    ("MEC", "2p2h / MEC", "#2F855A"),
    ("RES", "RES", "#DD6B20"),
    ("DIS", "DIS", "#C53030"),
    ("COH", "COH", "#975A16"),
    ("Other", "Other", "#805AD5"),
)

FINAL_STATE_CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("nu_mu CC 1p0pi", r"$\nu_{\mu}$ CC 1p0$\pi$", "#2B6CB0"),
    ("nu_mu CC Np0pi", r"$\nu_{\mu}$ CC Np0$\pi$", "#2F855A"),
    ("nu_mu CC Other", r"$\nu_{\mu}$ CC Other", "#DD6B20"),
    ("nu NC", r"$\nu$ NC", "#C53030"),
    ("Other nu", r"Other $\nu$", "#805AD5"),
)

PHI_TICKS = (-180.0, -90.0, 0.0, 90.0, 180.0)
PHI_TICK_LABELS = ("-180", "-90", "0", "90", "180")
TKI_ANGLE_TICKS = (0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0)
TKI_ANGLE_LABELS = ("0", "25", "50", "75", "100", "125", "150", "175")
TKI_XSEC_EXP: dict[str, int] = {"delta_p_T": -37,"delta_alpha_T": -40,"delta_phi_T": -39}
TKI_XSEC_VARS: frozenset[str] = frozenset(TKI_XSEC_EXP.keys())

CUSTOM_BIN_EDGES: dict[str, tuple[float, ...]] = {
    "muon_p": (0.22, 0.27, 0.32, 0.37, 0.42, 0.47, 0.52, 0.57, 0.62, 0.7, 0.8, 0.9, 1.0),
    "muon_cos_theta": (-1.0, -0.75, -0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.0),
    "proton_p": (0.3, 0.37, 0.44, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
    "proton_cos_theta": (-1.0, -0.7, -0.4, -0.1, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0),
    "delta_p_T": (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.55, 0.65, 0.8, 1.0),
    "delta_alpha_T": (0.0, 25.0, 50.0, 75.0, 100.0, 120.0, 140.0, 160.0, 180.0),
    "delta_phi_T": (0.0, 10.0, 20.0, 30.0, 40.0, 55.0, 70.0, 90.0, 110.0, 130.0, 150.0, 180.0),
}

LegendLoc = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
]
PlotSpec = tuple[str, str, str, str, int, float, float, LegendLoc, float, bool]

# (column, title, xlabel, bin_suffix, nbins, xmin, xmax, legend_loc, ymax_scale, fold_overflow)
PLOT_SPECS: tuple[PlotSpec, ...] = (
    ("muon_p", "Muon Momentum", r"$p_{\mu}$ [GeV/c]", " / bin", 12, 0.22, 1.0, "upper right", 1.30, False),
    ("muon_cos_theta", "Muon Scattering Angle", r"$\cos\theta_{\mu}$", " / bin", 14, -1.0, 1.0, "upper left", 1.30, False),
    ("muon_phi", "Muon Azimuthal Angle", r"$\phi_{\mu}$ [deg]", " / 15 deg", 24, -180.0, 180.0, "upper right", 1.75, False),
    ("proton_p", "Proton Momentum", r"$p_{p}$ [GeV/c]", " / bin", 13, 0.3, 1.0, "upper right", 1.30, False),
    ("proton_cos_theta", "Proton Scattering Angle", r"$\cos\theta_{p}$", " / bin", 10, -1.0, 1.0, "upper left", 1.30, False),
    ("proton_phi", "Proton Azimuthal Angle", r"$\phi_{p}$ [deg]", " / 15 deg", 24, -180.0, 180.0, "upper right", 1.75, False),
    ("muon_p_T", "Muon Transverse Momentum", r"$p_{T}^{\mu}$ [GeV/c]", " / 0.05 GeV/c", 24, 0.0, 1.2, "upper right", 1.30, True),
    ("proton_p_T", "Proton Transverse Momentum", r"$p_{T}^{p}$ [GeV/c]", " / 0.05 GeV/c", 24, 0.0, 1.2, "upper right", 1.30, True),
    ("delta_p_T", "Transverse Momentum Imbalance", r"$\delta p_{T}$ [GeV/c]", " / bin", 12, 0.0, 1.0, "upper right", 1.30, True),
    ("delta_phi_T", "Transverse Opening Angle", r"$\delta\phi_{T}$ [deg]", " / bin", 11, 0.0, 180.0, "upper right", 1.30, False),
    ("delta_alpha_T", "Transverse Boosting Angle", r"$\delta\alpha_{T}$ [deg]", " / bin", 8, 0.0, 180.0, "upper left", 1.65, False),
)
PLOT_SPEC_MAP = {spec[0]: spec for spec in PLOT_SPECS}


# Infer top-right simulation label from sample name or label text.
def infer_generator_label(text: str) -> str:
    """Return bold simulation header text based on generator keywords."""
    low = text.lower()
    if "genie" in low:
        return "GENIE Simulation"
    if "gibuu" in low:
        return "GiBUU Simulation"
    return ""


# Format top-right simulation header so generator name is bold and 'Simulation' is normal weight.
def format_generator_title(generator_label: str) -> str:
    """Bold generator names while keeping the trailing 'Simulation' word regular weight."""
    if not generator_label:
        return ""
    if generator_label.endswith(" Simulation"):
        prefix = generator_label[: -len(" Simulation")]
        parts = [rf"$\mathbf{{{part}}}$" for part in prefix.split(" & ")]
        return f"{' & '.join(parts)} Simulation"
    return rf"$\mathbf{{{generator_label}}}$"


# Format differential cross-section y-axis label with units and target normalization.
def format_xsec_ylabel(xlabel: str, per_nucleon: bool = False) -> str:
    """Build fraction d(sigma)/dX and fraction-unit label; power of 10 is shown top-left."""
    target = "nucleon" if per_nucleon else "Ar"
    if "[" in xlabel and xlabel.endswith("]"):
        sym_part, rest = xlabel.split("[", 1)
        sym = sym_part.strip().strip("$")
        unit = rest[:-1].strip()
        if "/" in unit:
            unit_math = "/".join(rf"\mathrm{{{p}}}" if p != "c" else "c" for p in unit.split("/"))
            denom = rf"({unit_math})\,\mathrm{{{target}}}"
        else:
            denom = rf"\mathrm{{{unit}}}\,\mathrm{{{target}}}"
        return rf"$\frac{{d\sigma}}{{d{sym}}}\ \left[\frac{{\mathrm{{cm}}^{{2}}}}{{{denom}}}\right]$"
    sym = xlabel.strip().strip("$")
    return rf"$\frac{{d\sigma}}{{d{sym}}}\ \left[\frac{{\mathrm{{cm}}^{{2}}}}{{\mathrm{{{target}}}}}\right]$"


# Draw and save a single interaction-channel stacked or total-only PDF histogram.
def draw_stacked_hist(
    df: pd.DataFrame,
    spec: PlotSpec,
    out_pdf: Path,
    sample_label: str,
    gen_label: str,
    normalize: bool = True,
    xsec: bool = False,
    per_nucleon: bool = False,
    n_files: int = 1,
    stacked: bool = True,
    group_col: str = "mode",
    channels: tuple[tuple[str, str, str], ...] = STACK_CHANNELS,
) -> None:
    """Render one weighted channel-stacked (or total-only) histogram from a selected DataFrame."""
    col, title, xlabel, bin_suffix, nbins, xmin, xmax, legend_loc, ymax_scale, fold_overflow = spec
    if col in CUSTOM_BIN_EDGES:
        edges = np.asarray(CUSTOM_BIN_EDGES[col], dtype=float)
    else:
        edges = np.linspace(xmin, xmax, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_widths = np.diff(edges)

    values = df[col].to_numpy(dtype=float)
    weights = df["weight"].to_numpy(dtype=float)
    groups = df[group_col].to_numpy()
    valid = np.isfinite(values)
    values, weights, groups = values[valid], weights[valid], groups[valid]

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
    tot_vals = tot_w * scale
    tot_errs = np.sqrt(tot_w2) * scale

    total_label = f"Total {len(values):,} events"

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(
        left=PAD_MARGINS["left"],
        right=1.0 - PAD_MARGINS["right"],
        bottom=PAD_MARGINS["bottom"],
        top=1.0 - PAD_MARGINS["top"],
    )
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

    baseline = np.zeros_like(tot_vals)
    channel_entries: list[tuple[Artist, str]] = []
    if stacked:
        # Stack bottom-to-top in reversed order so the first channel appears on top and the last at the bottom.
        for ch_key, ch_label, ch_color in reversed(channels):
            ch_mask = groups == ch_key
            ch_w, _ = np.histogram(values[ch_mask], bins=edges, weights=weights[ch_mask])
            ch_int = float(ch_w.sum())
            if ch_int <= 0.0:
                continue
            top = baseline + ch_w * scale
            lbl = f"{ch_label} ({100.0 * ch_int / tot_int:.1f}%)"
            patch = ax.stairs(
                top,
                edges,
                baseline=baseline,
                fill=True,
                color=ch_color,
                alpha=0.85,
                edgecolor=ch_color,
                linewidth=0.3,
                label=lbl,
                zorder=2,
            )
            channel_entries.append((patch, lbl))
            baseline = top
        channel_entries.reverse()

    total_handle = ax.stairs(
        tot_vals,
        edges,
        color="#111111",
        linestyle="-",
        linewidth=(1.6 if stacked else 1.8),
        label=total_label,
        zorder=4,
    )
    ax.errorbar(
        centers,
        tot_vals,
        yerr=tot_errs,
        fmt="none",
        ecolor="#111111",
        elinewidth=1.2,
        capsize=0,
        zorder=4,
    )

    y_peak = float(np.max(tot_vals + tot_errs))
    y_base = "Normalized Events" if normalize else "Entries"
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0.0, ymax_scale * y_peak or 1.0)
    if col in {"muon_phi", "proton_phi"}:
        ax.set_xticks(PHI_TICKS)
        ax.set_xticklabels(PHI_TICK_LABELS)
    elif col in {"delta_phi_T", "delta_alpha_T"}:
        ax.set_xticks(TKI_ANGLE_TICKS)
        ax.set_xticklabels(TKI_ANGLE_LABELS)

    if gen_label:
        ax.set_title(format_generator_title(gen_label), loc="right", fontsize=HEADER_SIZE, pad=8)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE, loc="right")
    if xsec:
        ax.set_title(rf"$\times 10^{{{xsec_exp}}}$", loc="left", fontsize=HEADER_SIZE, pad=8)
        ax.set_ylabel(format_xsec_ylabel(xlabel, per_nucleon=per_nucleon), fontsize=LABEL_SIZE + 3, loc="top")
    else:
        ax.set_ylabel(y_base + bin_suffix, fontsize=LABEL_SIZE, loc="top")

    leg = ax.legend(
        [total_handle, *(h for h, _ in channel_entries)],
        [total_label, *(lbl for _, lbl in channel_entries)],
        loc=legend_loc,
        title=sample_label,
        title_fontsize=LEGEND_SIZE,
        alignment="left",
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.8,
    )
    if "GENIE" in gen_label:
        fig.canvas.draw()
        bbox = leg.get_window_extent().transformed(ax.transAxes.inverted())
        if "left" in legend_loc:
            ax.text(bbox.x0 + 0.014, bbox.y0 - 0.005, GENIE_NOTE, transform=ax.transAxes, ha="left", va="top", fontsize=NOTE_SIZE, color="#444444")
        else:
            ax.text(bbox.x1 - 0.014, bbox.y0 - 0.005, GENIE_NOTE, transform=ax.transAxes, ha="right", va="top", fontsize=NOTE_SIZE, color="#444444")

    fig.savefig(out_pdf)
    plt.close(fig)


# Generate all requested channel-stacked PDF plots from a selected DataFrame.
def plot_stacked_dataframe(
    df: pd.DataFrame,
    out_dir: str | Path,
    sample_name: str = "",
    sample_label: str = INTERACTION_LABEL,
    normalize: bool = True,
    var_keys: Sequence[str] | None = None,
    xsec: bool = True,
    per_nucleon: bool = False,
    n_files: int = 1,
) -> list[Path]:
    """Save channel-stacked PDF histograms (TKI as d(sigma)/dX, kinematics event-normalized)."""
    specs = [PLOT_SPEC_MAP[k] for k in var_keys] if var_keys is not None else list(PLOT_SPECS)
    gen_label = infer_generator_label(f"{sample_label} {sample_name}")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    has_final_state = "final_state" in df.columns
    written: list[Path] = []
    summary_rows: list[tuple[PlotSpec, Path, bool, str]] = []
    for spec in specs:
        use_xsec = xsec and (spec[0] in TKI_XSEC_VARS)
        pdf_path = target / f"{spec[0]}.pdf"
        draw_stacked_hist(
            df,
            spec,
            pdf_path,
            sample_label=sample_label,
            gen_label=gen_label,
            normalize=normalize,
            xsec=use_xsec,
            per_nucleon=per_nucleon,
            n_files=n_files,
            stacked=True,
            group_col="mode",
            channels=STACK_CHANNELS,
        )
        written.append(pdf_path)
        summary_rows.append((spec, pdf_path, use_xsec, "mode"))

        if has_final_state:
            fs_pdf = target / f"{spec[0]}_fs.pdf"
            draw_stacked_hist(
                df,
                spec,
                fs_pdf,
                sample_label=sample_label,
                gen_label=gen_label,
                normalize=normalize,
                xsec=use_xsec,
                per_nucleon=per_nucleon,
                n_files=n_files,
                stacked=True,
                group_col="final_state",
                channels=FINAL_STATE_CHANNELS,
            )
            written.append(fs_pdf)
            summary_rows.append((spec, fs_pdf, use_xsec, "fs"))

        if spec[0] in TKI_XSEC_VARS:
            total_pdf = target / f"{spec[0]}_total.pdf"
            draw_stacked_hist(
                df,
                spec,
                total_pdf,
                sample_label=sample_label,
                gen_label=gen_label,
                normalize=normalize,
                xsec=use_xsec,
                per_nucleon=per_nucleon,
                n_files=n_files,
                stacked=False,
            )
            written.append(total_pdf)
            summary_rows.append((spec, total_pdf, use_xsec, "tot"))

    kin_mode = "normalized" if normalize else "unnormalized"
    if xsec:
        tgt_name = "nucleon" if per_nucleon else "Ar"
        mode = f"TKI: xsec / {tgt_name} (n_files={n_files}), kinematics: {kin_mode}"
    else:
        mode = kin_mode
    w_px, h_px = int(FIGSIZE[0] * 100), int(FIGSIZE[1] * 100)
    print(f"[PLOTS] {len(written)} PDFs saved to {target.resolve()} ({mode}, {w_px}x{h_px})")
    for spec, pdf_path, is_xsec, kind in summary_rows:
        col, title, _xlabel, bin_suffix, nbins, xmin, xmax, _loc, _ys, fold_ovf = spec
        if is_xsec:
            tag = f"[xsec,{kind}]"
        else:
            base = "norm" if normalize else "entries"
            tag = f"[{base},{kind}]"
        bin_note = " (variable bins)" if col in CUSTOM_BIN_EDGES else bin_suffix
        ovf = ", under/overflow folded" if fold_ovf else ""
        print(f"  - {pdf_path.name:28s} {tag:13s} | {title:29s} | bins={nbins:2d} [{xmin:g}, {xmax:g}]{bin_note}{ovf}")
    return written


# Define CLI arguments for standalone stacked plotting from a saved Parquet DataFrame.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot interaction-channel stacked PDFs from a PyFlatAna Parquet DataFrame."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        metavar="FILE",
        help="Input Parquet DataFrame file.",
    )
    parser.add_argument(
        "-o", "--out",
        default=None,
        metavar="DIR",
        help="Output plot directory (default: output/plots/<input_stem>).",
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
        "--no-norm",
        action="store_true",
        help="Disable normalization (draw weighted entries).",
    )
    parser.add_argument(
        "--xsec",
        action="store_true",
        dest="xsec",
        help="Plot TKI variables as d(sigma)/dX (delta_p_T: 10^-37, delta_phi_T: 10^-39, delta_alpha_T: 10^-40 cm^2) (default).",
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
        help="Number of hadd-merged files represented by the input (default: 1).",
    )
    return parser


# Parse CLI arguments and render stacked PDF plots from the input Parquet DataFrame.
def main() -> None:
    args = build_parser().parse_args()
    in_path = Path(args.input)
    out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR / "plots" / in_path.stem
    log_path = out_dir / "stack_hist.log"
    with tee_stdout(log_path):
        print(f"[INPUT] {in_path.resolve()}")
        df = pd.read_parquet(in_path)
        plot_stacked_dataframe(
            df,
            out_dir=out_dir,
            sample_name=in_path.name,
            sample_label=args.label,
            normalize=not args.no_norm,
            var_keys=args.vars,
            xsec=args.xsec,
            per_nucleon=args.per_nucleon,
            n_files=args.n_files,
        )
        print(f"[LOG] {log_path.resolve()}")


if __name__ == "__main__":
    main()
