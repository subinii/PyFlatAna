# PyFlatAna

A framework for analyzing NUISANCE Flat files with `uproot` and performing vectorized object and event selection with `awkward`.

## Directory Structure

```text
PyFlatAna/
├── pyproject.toml         # PEP 621 package metadata, dependencies & console_scripts
├── pyrightconfig.json     # Type-checker configuration
├── src/
│   ├── run.py             # CLI entrypoint (selection -> Parquet -> stacked plots)
│   ├── analyzer.py        # Flatrootfile reader, object/event selection, flux normalization
│   ├── stack_hist.py      # Scattering channel-stacked PDF plotter
│   ├── compare_hist.py    # Multi-sample Parquet overlay plotter with ratio/diff subplot
│   ├── wiener_svd.py      # NumPy 1:1 port of `sbn_analyzer/Utils/WienerSVD.C`
│   └── unfold_tki.py      # Wiener-SVD unfolding for flatrootfiles samples using detector (R, cov_syst) from TKI paper.
├── htcondor/              # HTCondor job submission scripts (transfers src/)
│   ├── condor_ana.sub     # HTCondor submit template
│   ├── run_ana_condor.sh  # Worker wrapper script (`src/run.py`)
│   └── submit_ana.sh      # User submit script (saves .sub into output/<name>/)
├── input/                 # Input `*.flat.root` files
└── output/                # Saved outputs (parquet files, plots, logs)
```

## Environment Setup

Activate the existing virtual environment:

```bash
git clone https://github.com/subinii/PyFlatAna.git
cd PyFlatAna
```

To recreate the environment from scratch (Python 3.9–3.13 supported):

```bash
python3 -m venv .venv # Initial venv install (one time)
source .venv/bin/activate

# Update pip to the latest version
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e .
```

The editable install exposes the `pyflatana`, `pyflatana-stack`, `pyflatana-compare`, and `pyflatana-unfold` console commands inside `.venv/bin/`. Alternatively, run any script directly via `.venv/bin/python src/<script>.py`.

## Quick Start (Local)

Place your `*.flat.root` file(s) inside `input/` or list their absolute paths in a text file (blank lines and `#` comments are ignored):

```bash
# 1) Run selection + TKI reconstruction and save output/<output_label>/<output_label>.parquet
#    Use --save-parquet (default) or --no-parquet to control Parquet saving.
.venv/bin/python src/run.py -f filelist.txt -o <output_label> --save-parquet

# 2) Run full pipeline: selection -> TKI -> Parquet -> stacked/TKI plots -> Wiener-SVD unfolding
#    All outputs are saved inside output/<output_label>/:
#      output/<output_label>/<output_label>.parquet
#      output/<output_label>/<output_label>.log
#      output/<output_label>/plots/*.pdf        (from --plot)
#      output/<output_label>/unfold_tki/*.pdf   (from --unfold)
#    TKI variables: variable-width bins, Differential cross section 
#       d(sigma)/dX [cm^2 / unit / Ar] of delta_p_T (x10^-37), delta_phi_T (x10^-39), delta_alpha_T (x10^-40)
#      Outputs mode-stacked (<var>.pdf), final-state-stacked (<var>_fs.pdf), 
#      and unstacked TKI total-only (<var>_total.pdf) plots
#    Other kinematics histograms: area-normalized in event units
#      (muon_p, muon_cos_theta, proton_p, proton_cos_theta use SBND paper bins)
.venv/bin/python src/run.py -i input/<flat rootfile> -o <output_label> --save-parquet --plot --unfold

# 3) Optional cross-section / normalization overrides (skip Parquet with --no-parquet)
.venv/bin/python src/run.py -f filelist.txt -o <output_label> --no-parquet --plot --unfold --per-nucleon
#    Use --no-xsec to disable d(sigma)/dX on TKI variables, and --no-norm for raw weighted entries.

# 4) Plot directly from a saved DataFrame
.venv/bin/python src/stack_hist.py -i output/<output_label>/<output_label>.parquet

# 5) Compare two or more Parquet DataFrames with bottom ratio/diff subplot
#    Use --tki-only to draw only delta_p_T, delta_phi_T, delta_alpha_T; --subplot {ratio,diff,none}
.venv/bin/python src/compare_hist.py \
    -i output/<sample_a>/<sample_a>.parquet "GENIEv3_4_0 AR23_20i_00_000" \
    -i output/<sample_b>/<sample_b>.parquet "GENIEv3_8_0 AR25_20m_01_002" \
    -o compare_tunes --subplot ratio

# 6) Standalone Wiener-SVD unfolding from Parquet or .flat.root using -i (no paper experimental data)
#    Reads only detector (response, cov_syst, binning, meta_xsec_unit) from
#    input/data_release-sbnd_numu_cc1p0pi.root (arXiv:2610.39042), or pass
#    --detector-file <path> / set PYFLATANA_DETECTOR_FILE.
#    Legend label after FILE is optional (auto-inferred from filename if omitted).
#    Supports all 7 variables (proton_p, muon_p, muon_cos_theta, proton_cos_theta,
#    delta_p_T, delta_phi_T, delta_alpha_T); use --vars COL... or --tki-only to filter.
#    Outputs per variable (two-panel subplot PDFs 800x800, single-panel PDFs 800x600, top-right 'GENIE Simulation'):
#      <var>_unfolded.pdf             (unfolded target vs Ac-smeared truth/prior)
#      <var>_before_after_ac.pdf      (MC before vs after Ac regularization, After/Before ratio)
#      <var>_true_vs_reg.pdf          (2D True vs Regularized Ac heatmap on physical bins)
#      <var>_wf.pdf                   (Wiener filter weights; skip with --no-diagnostics)
#      <var>_private_vs_arxiv_true.pdf, <var>_private_vs_arxiv_reg.pdf,
#      <var>_before_after_with_arxiv.pdf (Private vs arXiv:2610.39042 GENIE v3.4.0 AR23_20i_00_000, no data)
#    Defaults to <input_dir>/unfold_tki/ for Parquet input (or output/<label>/unfold_tki/ with -o <label>).
.venv/bin/python src/unfold_tki.py \
    -i output/genie_v3_4_0_tki_n3M/genie_v3_4_0_tki_n3M.parquet "Private GENIE v3.4.0 AR23_20i_00_000"
```

Every run prints and saves to `output/<output_label>/<output_label>.log` (alongside `<output_label>.parquet`): `[INPUT]` (filelist and resolved input file paths), `[SELECTION]` (total/selected/efficiency), `[CUTFLOW]` (sequential cut counts), `[MODES]` (per-mode total, selected, efficiency, and share), `[FINAL_STATES]` (per truth-level final-state total, selected, efficiency, and share), `[NORM]` (effective job count `n_eff`), `[SAVED]`, `[PLOTS]`, and `[LOG]`. Standalone `src/stack_hist.py`, `src/compare_hist.py`, and `src/unfold_tki.py` runs also save `<script>.log` (including `[INPUT]` paths) inside their output folder.

## Running on HTCondor

From inside `htcondor/` (or from `PyFlatAna/` via `./htcondor/submit_ana.sh`). Put one absolute `*.flat.root` path per line inside `filelist.txt` (relative lookup checks the current directory, `PyFlatAna/`, and `PyFlatAna/input/`):

```bash
# Preview generated submit header and command without submitting
./submit_ana.sh -f filelist.txt -o my_tki --plot --dry-run

# Save Parquet and generate stacked PDF plots
./submit_ana.sh -f filelist.txt -o my_tki --plot

# Save DataFrame (Parquet) only (default)
./submit_ana.sh -f filelist.txt -o my_tki --df-only
```

Condor saves:
- Submit file: `output/<output_name>/condor_ana.sub`
- Logs: `output/<output_name>/log/{condor_log,output,error}_*.{log,out,err}`
- Job outputs: `output/<output_name>/<output_name>_<SEED>/<output_name>.parquet` (and `plots/*.pdf` when `--plot` is set)

## Flux / Multi-Job Normalization

`FlatAnalyzer` reads `FlatTree_EVT` and `FlatTree_FLUX` from every input `*.flat.root` file and computes the effective job count automatically:

```text
evt_scale = (sum(FlatTree_EVT) / sum(FlatTree_FLUX)) * 1e-38
n_eff     = sum(fScaleFactor) / evt_scale
```

Because `nuisflat` defines `fScaleFactor = ((EVT / FLUX) * 1e-38) / N_events` per sub-run, summing unweighted `fScaleFactor` recovers the exact effective sub-run count for both GENIE (`Weight = 1`) and weighted generators like GiBUU (`Weight = perweight`, including multi-run `num_runs_SameEnergy` `hadd` outputs). Each selected event's stored `scale_factor` is already divided by `n_eff`, so both `hadd`-merged files and multi-file filelists produce consistent flux-averaged differential cross sections without passing `--n-files` manually.

## Customizing Selections

Edit [analyzer.py](src/analyzer.py) directly:

- **`DEFAULT_BRANCHES`**
  - Add or remove `FlatTree_VARS` branches read by `uproot`.
- **`FlatAnalyzer.select_objects(events)`**
  - Adjust momentum thresholds directly inside `select_objects()`: `muon_p in [0.22, 1.0]`, `proton_p in [0.3, 1.0]`, `pion_p >= 0.07`, `pi0`, and heavier mesons.
  - Returns `muons` and `protons` (`px`, `py`, `pz`, `E`, `p`, `cos_theta`, `phi` in degrees), `n_protons`, `veto_protons_p`, `n_veto_protons`, `ch_pions_p`, `n_ch_pions`, `pi0_p`, `n_pi0`, `heavy_mesons_p`, and `n_heavy_mesons`.
- **`FlatAnalyzer.classify_mode(mode)`**
  - Maps `|Mode|` codes to `SCATTERING_MODES` indices (`QE`, `MEC`, `RES`, `DIS`, `COH`, `Other`; lookup via `SCATTERING_MODE_ID`).
- **`FlatAnalyzer.classify_final_state(events)`**
  - Maps events to truth-level (unthresholded) `FINAL_STATES` indices using `PDGnu`, `cc`, and `pdg`:
    - `nu_mu CC 1p0pi`: `PDGnu == 14`, `cc == 1`, `n_true_p == 1`, `n_true_pi == 0`, `n_true_heavy == 0`
    - `nu_mu CC Np0pi`: `PDGnu == 14`, `cc == 1`, `n_true_p >= 2`, `n_true_pi == 0`, `n_true_heavy == 0`
    - `nu_mu CC Other`: remaining `PDGnu == 14`, `cc == 1` events
    - `nu NC`: `cc != 1`
    - `Other nu`: `cc == 1`, `PDGnu != 14`
- **`FlatAnalyzer.select_events(events, objects)`**
  - Default CC1p0pi-like selection built from `_selection_cuts()`, shared with `print_selection_summary()`.
- **`FlatAnalyzer.reconstruct_tki(sel_objects)`**
  - Uses 4-momentum `(px, py)` directly to compute `muon_p_T`, `proton_p_T`, vector-sum magnitude `delta_p_T`, opening angle `delta_phi_T` (deg), and boosting angle `delta_alpha_T` (deg).
- **`FlatAnalyzer.build_dataframe(...)`**
  - Builds 25 flat columns (including `final_state_id` and `final_state`) with `scale_factor` pre-normalized by `n_eff`.
- **`FlatAnalyzer.run(input_paths)`**
  - Runs loading, normalization, selection, summary printing, TKI reconstruction, and returns the selected `pandas.DataFrame` (saved as `.parquet` in [run.py](src/run.py)).
