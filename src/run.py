"""CLI entrypoint for the PyFlatAna selection -> Parquet -> stacked-plot pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Generator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import sys
from typing import TextIO

import pandas as pd

from analyzer import FlatAnalyzer

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "output"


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


# Read non-empty, non-comment *.flat.root file paths from a text filelist.
def load_filelist(filelist_path: str | Path) -> list[str]:
    """Parse absolute or relative input paths from a text filelist (ignoring blank lines and # comments)."""
    p = Path(filelist_path)
    if not p.is_file():
        raise FileNotFoundError(f"Filelist not found: {p}")
    paths: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        paths.append(entry)
    if not paths:
        raise ValueError(f"Filelist contains no input paths: {p}")
    return paths


# Resolve output folder path under output/<name>/ when a bare name or None is provided.
def resolve_output_dir(raw: str | Path | None, first_input: str | Path) -> Path:
    """Return destination output directory for Parquet and optional plot outputs."""
    if raw is None:
        stem = Path(first_input).name.replace(".flat.root", "").replace(".root", "")
        return DEFAULT_OUT_DIR / f"{stem}_selected"
    out = Path(raw)
    if not out.is_absolute() and len(out.parts) == 1:
        return DEFAULT_OUT_DIR / out
    return out


# Resolve output Parquet filename inside out_dir.
def resolve_parquet_path(out_dir: Path, output_name: str | None = None) -> Path:
    """Return destination Parquet path inside out_dir, appending '.parquet' unless present."""
    name = output_name if output_name else out_dir.name
    pq = out_dir / name
    if pq.suffix.lower() != ".parquet":
        pq = pq.with_name(f"{pq.name}.parquet")
    return pq


# Save the selected DataFrame as a Parquet file.
def save_dataframe(df: pd.DataFrame, output_path: Path) -> Path:
    """Write DataFrame to output_path in Parquet format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return output_path


# Resolve plot output directory (defaults to <out_dir>/plots/).
def resolve_plot_dir(plot_dir: str | Path | None, out_dir: Path) -> Path:
    """Return target directory for stacked PDF plots."""
    if plot_dir is None:
        return out_dir / "plots"
    out = Path(plot_dir)
    if not out.is_absolute() and len(out.parts) == 1:
        return out_dir / out
    return out


# Resolve unfolding output directory (defaults to <out_dir>/unfold_tki/).
def resolve_unfold_dir(unfold_dir: str | Path | None, out_dir: Path) -> Path:
    """Return target directory for Wiener-SVD unfolding PDF plots."""
    if unfold_dir is None:
        return out_dir / "unfold_tki"
    out = Path(unfold_dir)
    if not out.is_absolute() and len(out.parts) == 1:
        return out_dir / out
    return out


# Define CLI flags for input files or filelist, output folder, and optional stacked plotting.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run FlatAnalyzer event/object selection, save Parquet, and optionally plot stacks."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "-i", "--input",
        nargs="+",
        metavar="FILE",
        help="Input *.flat.root file(s).",
    )
    src.add_argument(
        "-f", "--filelist",
        metavar="TXT",
        help="Text file listing input *.flat.root path(s) (one path per line; # for comments).",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        metavar="DIR",
        help="Output folder name under output/ or explicit path (default: output/<input>_selected).",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        metavar="NAME",
        help="Optional Parquet basename without extension (default: output folder name).",
    )
    parser.add_argument(
        "--save-parquet",
        dest="save_parquet",
        action="store_true",
        help="Save selected DataFrame to Parquet after selection and TKI reconstruction (default).",
    )
    parser.add_argument(
        "--no-parquet",
        dest="save_parquet",
        action="store_false",
        help="Skip saving selected DataFrame to Parquet.",
    )
    parser.set_defaults(save_parquet=True)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate channel-stacked and TKI PDF plots.",
    )
    parser.add_argument(
        "--unfold",
        action="store_true",
        help="Run Wiener-SVD unfolding and save PDFs into output/<output_label>/unfold_tki/.",
    )
    parser.add_argument(
        "--unfold-dir",
        default=None,
        metavar="DIR",
        help="Optional unfolding output directory (default: <output_dir>/unfold_tki).",
    )
    parser.add_argument(
        "--sample-label",
        default=None,
        metavar="LABEL",
        help="Optional legend label for unfolding plots (default: inferred from input filename).",
    )
    parser.add_argument(
        "--detector-file",
        default=None,
        metavar="ROOT",
        help="Optional detector ROOT file supplying (response, cov_syst, binning) for --unfold.",
    )
    parser.add_argument(
        "--c-type",
        type=int,
        default=2,
        choices=(0, 1, 2, 3),
        help="Wiener-SVD regularization matrix type (default: 2).",
    )
    parser.add_argument(
        "--norm-type",
        type=float,
        default=0.0,
        help="Wiener-SVD signal normalization exponent (default: 0.0).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Skip Wiener filter diagnostic PDFs when --unfold is enabled.",
    )
    parser.add_argument(
        "--plot-dir",
        default=None,
        metavar="DIR",
        help="Optional plot output directory (default: <output_dir>/plots).",
    )
    parser.add_argument(
        "--no-norm",
        action="store_true",
        help="Disable normalization when --plot is enabled.",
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
        default=None,
        help="Optional extra divisor for --xsec (default: 1, since analyzer auto-normalizes via FlatTree_EVT/FLUX).",
    )
    parser.add_argument(
        "--vars",
        nargs="+",
        default=None,
        metavar="COL",
        help="Optional subset of DataFrame columns to plot when --plot is enabled.",
    )
    return parser


# Parse CLI flags, run FlatAnalyzer, optionally save Parquet, plot stacks/TKI, and unfold with Wiener-SVD.
def main() -> None:
    args = build_parser().parse_args()
    input_paths = load_filelist(args.filelist) if args.filelist else list(args.input)
    out_dir = resolve_output_dir(args.output, input_paths[0])
    parquet_path = resolve_parquet_path(out_dir, output_name=args.output_name)
    log_path = parquet_path.with_suffix(".log")

    with tee_stdout(log_path):
        if args.filelist:
            print(f"[INPUT] filelist={Path(args.filelist).resolve()} | files={len(input_paths)}")
        else:
            print(f"[INPUT] files={len(input_paths)}")
        for p in input_paths:
            print(f"  - {Path(p).resolve()}")

        analyzer = FlatAnalyzer()
        df = analyzer.run(input_paths)

        if args.save_parquet:
            saved = save_dataframe(df, parquet_path)
            print(f"[SAVED] {saved.resolve()}")
            sample_stem = saved.stem
        else:
            sample_stem = parquet_path.stem

        if args.plot:
            from stack_hist import plot_stacked_dataframe

            target_plot_dir = resolve_plot_dir(args.plot_dir, out_dir)
            plot_stacked_dataframe(
                df,
                out_dir=target_plot_dir,
                sample_name=f"{Path(input_paths[0]).name} {sample_stem}",
                normalize=not args.no_norm,
                var_keys=args.vars,
                xsec=args.xsec,
                per_nucleon=args.per_nucleon,
                n_files=args.n_files if args.n_files is not None else 1,
            )

        if args.unfold:
            from unfold_tki import DEFAULT_DETECTOR_FILE, RELEASE_VAR_MAP, infer_sample_label, unfold_dataframe

            target_unfold_dir = resolve_unfold_dir(args.unfold_dir, out_dir)
            unfold_label = args.sample_label or infer_sample_label(Path(input_paths[0]))
            unfold_vars = (
                [v for v in args.vars if v in RELEASE_VAR_MAP] or None
                if args.vars
                else None
            )
            unfold_dataframe(
                df,
                out_dir=target_unfold_dir,
                sample_label=unfold_label,
                detector_file=args.detector_file or DEFAULT_DETECTOR_FILE,
                var_keys=unfold_vars,
                c_type=args.c_type,
                norm_type=args.norm_type,
                per_nucleon=args.per_nucleon,
                n_files=args.n_files if args.n_files is not None else 1,
                no_diagnostics=args.no_diagnostics,
            )

        print(f"[LOG] {log_path.resolve()}")


if __name__ == "__main__":
    main()
