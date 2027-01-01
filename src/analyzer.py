"""Minimal uproot + awkward analyzer for NUISANCE FlatTree_VARS (*.flat.root).

Opens one or more flat ROOT files, loads the tree directly, and selects:
  - Muons: momentum in [muon_p_min, muon_p_max] and angles (cos_theta, phi)
  - Protons: momentum in [proton_p_min, proton_p_max] (vetoing extra protons with p >= proton_p_min)
  - Charged pions: momentum >= pion_p_min and multiplicity
  - Neutral pions (pi0): momentum >= pi0_p_min and multiplicity
  - Heavier mesons (non-pion mesons): momentum >= heavy_meson_p_min and multiplicity
  - Scattering mode: QE, MEC, RES, DIS, COH, Other (from |Mode|)
  - Final state (truth-level, unthresholded): nu_mu CC 1p0pi, nu_mu CC Np0pi,
    nu_mu CC Other, nu NC, Other nu

Note: FlatTree_VARS stores 3-momentum components (px, py, pz) rather than
precomputed pLep/pp/ppip/nProtons branches, so |p| is computed on load.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd
import uproot

DEFAULT_TREE = "FlatTree_VARS"

DEFAULT_BRANCHES: tuple[str, ...] = (
    # Event-level branches
    "Mode", "cc", "PDGnu", "PDGLep", "CosLep", "Weight", "fScaleFactor", "tgta",
    # Final-state particle (jagged) branches
    "pdg", "px", "py", "pz", "E",
)

SCATTERING_MODES: tuple[str, ...] = ("QE", "MEC", "RES", "DIS", "COH", "Other")
SCATTERING_MODE_ID: dict[str, int] = {name: idx for idx, name in enumerate(SCATTERING_MODES)}

FINAL_STATES: tuple[str, ...] = (
    "nu_mu CC 1p0pi",
    "nu_mu CC Np0pi",
    "nu_mu CC Other",
    "nu NC",
    "Other nu",
)
FINAL_STATE_ID: dict[str, int] = {name: idx for idx, name in enumerate(FINAL_STATES)}


class FlatAnalyzer:
    """Load FlatTree_VARS with uproot and perform object/event selection."""

    # Initialize the analyzer with the target TTree name and branch list.
    def __init__(
        self,
        tree_name: str = DEFAULT_TREE,
        branches: Sequence[str] = DEFAULT_BRANCHES,
    ) -> None:
        self.tree_name = tree_name
        self.branches = tuple(branches)
        self.last_evt_int = 0.0
        self.last_flux_int = 0.0
        self.last_n_eff = 1.0

    # Open input *.flat.root file(s), load branches into one awkward.Array, and sum EVT/FLUX integrals.
    def load_events(self, input_paths: Sequence[str | Path]) -> ak.Array:
        """Load FlatTree_VARS and accumulate FlatTree_EVT/FlatTree_FLUX integrals across inputs."""
        if not input_paths:
            raise ValueError("At least one input *.flat.root file is required.")

        arrays: list[ak.Array] = []
        evt_int = 0.0
        flux_int = 0.0
        for raw in input_paths:
            p = Path(raw)
            if not p.is_file():
                raise FileNotFoundError(f"Input *.flat.root file not found: {p}")
            with uproot.open(p) as tf:
                arr = tf[self.tree_name].arrays(list(self.branches), library="ak")
                if "FlatTree_EVT" in tf:
                    evt_int += float(np.sum(tf["FlatTree_EVT"].values()))
                if "FlatTree_FLUX" in tf:
                    flux_int += float(np.sum(tf["FlatTree_FLUX"].values()))
            if len(arr) > 0:
                arrays.append(arr)

        self.last_evt_int = evt_int
        self.last_flux_int = flux_int
        if not arrays:
            return ak.Array([])
        return arrays[0] if len(arrays) == 1 else ak.concatenate(arrays, axis=0)

    # Select final-state muons, protons, pions, and heavier mesons with momentum cuts.
    def select_objects(self, events: ak.Array) -> dict[str, ak.Array]:
        """Return selected muon, proton, charged/neutral pion, and heavy-meson quantities."""

        pdg = events["pdg"]
        abs_pdg = np.abs(pdg)
        px = events["px"]
        py = events["py"]
        pz = events["pz"]
        energy = events["E"]
        p = np.sqrt(px * px + py * py + pz * pz)

        # Object Selections
        muon_sel = (abs_pdg == 13) & (p >= 0.22) & (p <= 1.0)
        proton_loose_sel = (pdg == 2212) & (p >= 0.3)
        proton_sel = proton_loose_sel & (p <= 1.0)
        veto_proton_sel = proton_loose_sel & ~proton_sel
        ch_pion_sel = (abs_pdg == 211) & (p >= 0.07)
        pi0_sel = (pdg == 111)
        heavy_meson_sel = self._heavy_meson_mask(abs_pdg)

        # Apply object selection
        muon_p = p[muon_sel]
        protons_p = p[proton_sel]
        veto_protons_p = p[veto_proton_sel]
        ch_pions_p = p[ch_pion_sel]
        pi0_p = p[pi0_sel]
        heavy_mesons_p = p[heavy_meson_sel]

        # Compute muon and proton scattering/azimuthal angles (phi in degrees)
        muon_cos = ak.where(muon_p > 0.0, pz[muon_sel] / muon_p, 0.0)
        muon_phi = np.degrees(np.arctan2(py[muon_sel], px[muon_sel]))
        proton_cos = ak.where(protons_p > 0.0, pz[proton_sel] / protons_p, 0.0)
        proton_phi = np.degrees(np.arctan2(py[proton_sel], px[proton_sel]))

        

        return {
            "muons": ak.zip(
                {
                    "px": px[muon_sel],
                    "py": py[muon_sel],
                    "pz": pz[muon_sel],
                    "E": energy[muon_sel],
                    "p": muon_p,
                    "cos_theta": muon_cos,
                    "phi": muon_phi,
                }
            ),
            "protons": ak.zip(
                {
                    "px": px[proton_sel],
                    "py": py[proton_sel],
                    "pz": pz[proton_sel],
                    "E": energy[proton_sel],
                    "p": protons_p,
                    "cos_theta": proton_cos,
                    "phi": proton_phi,
                }
            ),
            "n_protons": ak.num(protons_p),
            "veto_protons_p": veto_protons_p,
            "n_veto_protons": ak.num(veto_protons_p),
            "ch_pions_p": ch_pions_p,
            "n_ch_pions": ak.num(ch_pions_p),
            "pi0_p": pi0_p,
            "n_pi0": ak.num(pi0_p),
            "heavy_mesons_p": heavy_mesons_p,
            "n_heavy_mesons": ak.num(heavy_mesons_p),
        }

    # Identify non-pion mesons (heavy mesons) from absolute PDG codes.
    @staticmethod
    def _heavy_meson_mask(abs_pdg: ak.Array) -> ak.Array:
        """Return boolean mask for mesons heavier than pions (excluding pi0 and pi+/-)."""
        return (
            (abs_pdg < 1000000000)
            & ((abs_pdg % 10000) >= 100)
            & ((abs_pdg % 10000) < 1000)
            & (abs_pdg != 111)  # except neutral pion
            & (abs_pdg != 211)  # except charged pion
        )

    # Map NUISANCE/NEUT |Mode| integers to SCATTERING_MODES channel indices.
    @staticmethod
    def classify_mode(mode: ak.Array | np.ndarray) -> np.ndarray:
        """Map NUISANCE/NEUT |Mode| codes to SCATTERING_MODES indices."""
        am = np.abs(np.asarray(mode, dtype=np.int64))
        out = np.full(am.shape, SCATTERING_MODE_ID["Other"], dtype=np.int64)
        out[am == 1] = SCATTERING_MODE_ID["QE"]
        out[am == 2] = SCATTERING_MODE_ID["MEC"]
        out[np.isin(am, [10, 11, 12, 13, 17, 22, 23])] = SCATTERING_MODE_ID["RES"]
        out[np.isin(am, [21, 26])] = SCATTERING_MODE_ID["DIS"]
        out[am == 16] = SCATTERING_MODE_ID["COH"]
        return out

    # Classify truth-level (unthresholded) neutrino final states into FINAL_STATES indices.
    @classmethod
    def classify_final_state(cls, events: ak.Array) -> np.ndarray:
        """Map events to truth-level FINAL_STATES indices without momentum thresholds."""
        pdg = events["pdg"]
        abs_pdg = np.abs(pdg)
        is_cc = np.asarray(events["cc"], dtype=np.int64) == 1
        is_numu = np.asarray(events["PDGnu"], dtype=np.int64) == 14

        n_true_p = np.asarray(ak.sum(pdg == 2212, axis=1), dtype=np.int64)
        n_true_pi = np.asarray(ak.sum((abs_pdg == 211) | (pdg == 111), axis=1), dtype=np.int64)
        n_true_heavy = np.asarray(ak.sum(cls._heavy_meson_mask(abs_pdg), axis=1), dtype=np.int64)

        out = np.full(len(events), FINAL_STATE_ID["nu_mu CC Other"], dtype=np.int64)
        out[~is_cc] = FINAL_STATE_ID["nu NC"]
        out[is_cc & ~is_numu] = FINAL_STATE_ID["Other nu"]

        is_numu_cc_0pi = is_cc & is_numu & (n_true_pi == 0) & (n_true_heavy == 0)
        out[is_numu_cc_0pi & (n_true_p == 1)] = FINAL_STATE_ID["nu_mu CC 1p0pi"]
        out[is_numu_cc_0pi & (n_true_p >= 2)] = FINAL_STATE_ID["nu_mu CC Np0pi"]
        return out

    # Compute individual boolean event-selection cut arrays shared by selection and cutflow reporting.
    def _selection_cuts(self, events: ak.Array, objects: dict[str, ak.Array]) -> dict[str, np.ndarray]:
        """Return ordered per-cut boolean numpy masks for CC1p0pi-like selection."""
        weight = np.asarray(events["Weight"], dtype=np.float64)
        return {
            "Valid weight (>0)": np.isfinite(weight) & (weight > 0.0),
            "CC interaction (cc == 1)": np.asarray(events["cc"], dtype=np.int64) == 1,
            "1 muon [0.22, 1.0]": np.asarray(ak.num(objects["muons"]) == 1, dtype=bool),
            "1 proton [0.3, 1.0]": np.asarray(objects["n_protons"] == 1, dtype=bool),
            "0 veto protons": np.asarray(objects["n_veto_protons"] == 0, dtype=bool),
            "0 charged pions": np.asarray(objects["n_ch_pions"] == 0, dtype=bool),
            "0 neutral pions": np.asarray(objects["n_pi0"] == 0, dtype=bool),
            "0 heavy mesons": np.asarray(objects["n_heavy_mesons"] == 0, dtype=bool),
        }

    # Build a 1D boolean event selection for CC1p0pi-like events with no extra protons or mesons.
    def select_events(self, events: ak.Array, objects: dict[str, ak.Array]) -> ak.Array:
        """Return a 1D boolean mask for CC1p0pi-like events with no heavier mesons.

        Cuts:
          - valid positive Weight and CC interaction (cc == 1)
          - exactly 1 muon in [muon_p_min, muon_p_max]
          - exactly 1 proton in [proton_p_min, proton_p_max], with no extra proton >= proton_p_min
          - 0 charged pions >= pion_p_min, 0 pi0 >= pi0_p_min, 0 heavier mesons >= heavy_meson_p_min
        """
        cuts = self._selection_cuts(events, objects)
        combined = np.ones(len(events), dtype=bool)
        for cut_mask in cuts.values():
            combined &= cut_mask
        return ak.Array(combined)

    # Print cutflow counts, per-mode, and per-final-state selected event breakdowns.
    def print_selection_summary(
        self,
        events: ak.Array,
        objects: dict[str, ak.Array],
        modes: np.ndarray,
        final_states: np.ndarray,
        mask: ak.Array,
    ) -> None:
        """Print total/selected counts, sequential cutflow, scattering-mode, and final-state breakdowns."""
        n_total = len(events)
        mask_np = np.asarray(mask, dtype=bool)
        n_sel = int(np.count_nonzero(mask_np))
        eff_all = (100.0 * n_sel / n_total) if n_total > 0 else 0.0
        print(f"[SELECTION] total={n_total:,} | selected={n_sel:,} ({eff_all:.2f}%)")

        cuts = self._selection_cuts(events, objects)
        running = np.ones(n_total, dtype=bool)
        print("[CUTFLOW]")
        for label, cut_mask in cuts.items():
            running &= cut_mask
            n_pass = int(np.count_nonzero(running))
            pct = (100.0 * n_pass / n_total) if n_total > 0 else 0.0
            print(f"  - {label:26s}: {n_pass:10,} ({pct:6.2f}%)")

        print("[MODES]")
        print(f"  {'Mode':6s} {'Total':>10s} {'Selected':>10s} {'Eff (%)':>9s} {'Share (%)':>10s}")
        for mode_id, mode_name in enumerate(SCATTERING_MODES):
            in_mode = modes == mode_id
            m_tot = int(np.count_nonzero(in_mode))
            m_sel = int(np.count_nonzero(in_mode & mask_np))
            m_eff = (100.0 * m_sel / m_tot) if m_tot > 0 else 0.0
            m_share = (100.0 * m_sel / n_sel) if n_sel > 0 else 0.0
            print(f"  {mode_name:6s} {m_tot:10,} {m_sel:10,} {m_eff:8.2f}% {m_share:9.2f}%")

        print("[FINAL_STATES]")
        print(f"  {'Final State':15s} {'Total':>10s} {'Selected':>10s} {'Eff (%)':>9s} {'Share (%)':>10s}")
        for fs_id, fs_name in enumerate(FINAL_STATES):
            in_fs = final_states == fs_id
            f_tot = int(np.count_nonzero(in_fs))
            f_sel = int(np.count_nonzero(in_fs & mask_np))
            f_eff = (100.0 * f_sel / f_tot) if f_tot > 0 else 0.0
            f_share = (100.0 * f_sel / n_sel) if n_sel > 0 else 0.0
            print(f"  {fs_name:15s} {f_tot:10,} {f_sel:10,} {f_eff:8.2f}% {f_share:9.2f}%")

    # Compute effective number of merged/split nuisflat sub-runs from FlatTree_EVT and FlatTree_FLUX.
    def _compute_n_eff(self, events: ak.Array, n_inputs: int) -> float:
        """Return effective sub-run count via unweighted sum(fScaleFactor) / ((EVT/FLUX)*1e-38).

        In NUISANCE nuisflat, each sub-run sets fScaleFactor = ((EVT / FLUX) * 1e-38) / N_events,
        so sum(fScaleFactor) recovers the exact sub-run count for both GENIE (Weight == 1) and
        weighted generators such as GiBUU (Weight == perweight).
        """
        sf = np.asarray(events["fScaleFactor"], dtype=np.float64)
        valid_sf = np.isfinite(sf) & (sf > 0.0)
        sf_sum = float(np.sum(sf[valid_sf]))

        if self.last_evt_int > 0.0 and self.last_flux_int > 0.0 and sf_sum > 0.0:
            evt_scale = (self.last_evt_int / self.last_flux_int) * 1e-38
            if evt_scale > 0.0:
                return sf_sum / evt_scale
        return float(max(1, n_inputs))

    # Compute angle in [0, 180] deg between paired row vectors (2D or 3D), returning NaN for zero norms.
    @staticmethod
    def _angle_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Return element-wise opening angle in degrees between arrays of shape (N, D)."""
        denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
        dot = np.sum(v1 * v2, axis=1)
        cos_ang = np.where(denom > 1e-12, dot / np.where(denom > 1e-12, denom, 1.0), np.nan)
        return np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))

    # Reconstruct transverse momentum magnitudes, vector sum, and opening/boosting angles from (px, py).
    def reconstruct_tki(self, sel_objects: dict[str, ak.Array]) -> dict[str, np.ndarray]:
        """Compute pT_mu, pT_p, delta_p_T, delta_phi_T, and delta_alpha_T using 2D (px, py) vectors."""
        muons = sel_objects["muons"]
        protons = sel_objects["protons"]
        if len(muons) == 0:
            empty = np.array([], dtype=np.float64)
            return {
                "muon_p_T": empty,
                "proton_p_T": empty,
                "delta_p_T": empty,
                "delta_phi_T": empty,
                "delta_alpha_T": empty,
            }

        muon_px = np.asarray(ak.fill_none(ak.firsts(muons["px"]), np.nan), dtype=np.float64)
        muon_py = np.asarray(ak.fill_none(ak.firsts(muons["py"]), np.nan), dtype=np.float64)
        proton_px = np.asarray(ak.fill_none(ak.firsts(protons["px"]), np.nan), dtype=np.float64)
        proton_py = np.asarray(ak.fill_none(ak.firsts(protons["py"]), np.nan), dtype=np.float64)

        # 2D transverse momentum vectors in the xy plane (shape: (N, 2))
        muon_pT_vec = np.column_stack([muon_px, muon_py])
        proton_pT_vec = np.column_stack([proton_px, proton_py])
        delta_pT_vec = muon_pT_vec + proton_pT_vec

        muon_p_T = np.linalg.norm(muon_pT_vec, axis=1)
        proton_p_T = np.linalg.norm(proton_pT_vec, axis=1)
        delta_p_T = np.linalg.norm(delta_pT_vec, axis=1)

        delta_phi_T = self._angle_between(-muon_pT_vec, proton_pT_vec)
        delta_alpha_T = self._angle_between(-muon_pT_vec, delta_pT_vec)

        return {
            "muon_p_T": muon_p_T,
            "proton_p_T": proton_p_T,
            "delta_p_T": delta_p_T,
            "delta_phi_T": delta_phi_T,
            "delta_alpha_T": delta_alpha_T,
        }

    # Flatten selected events, objects, scattering modes, final states, and TKI variables into a DataFrame.
    def build_dataframe(
        self,
        sel_events: ak.Array,
        sel_objects: dict[str, ak.Array],
        sel_modes: np.ndarray,
        tki: dict[str, np.ndarray],
        n_eff: float = 1.0,
        sel_final_states: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Convert selected event-level, muon, proton, multiplicity, and TKI info to a DataFrame."""
        if len(sel_events) == 0:
            return pd.DataFrame(
                columns=[
                    "mode_raw", "mode_id", "mode", "final_state_id", "final_state",
                    "weight", "scale_factor", "tgta", "cos_lep",
                    "muon_p", "muon_cos_theta", "muon_phi",
                    "proton_p", "proton_cos_theta", "proton_phi",
                    "muon_p_T", "proton_p_T", "delta_p_T", "delta_phi_T", "delta_alpha_T",
                    "n_protons", "n_veto_protons", "n_ch_pions", "n_pi0", "n_heavy_mesons",
                ]
            )

        muons = sel_objects["muons"]
        protons = sel_objects["protons"]
        mode_ids = np.asarray(sel_modes, dtype=np.int64)
        mode_names = [SCATTERING_MODES[int(i)] for i in mode_ids]
        if sel_final_states is None:
            fs_ids = self.classify_final_state(sel_events)
        else:
            fs_ids = np.asarray(sel_final_states, dtype=np.int64)
        fs_names = [FINAL_STATES[int(i)] for i in fs_ids]
        scale_factor = np.asarray(sel_events["fScaleFactor"], dtype=np.float64) / max(1e-12, n_eff)

        return pd.DataFrame(
            {
                "mode_raw": np.asarray(sel_events["Mode"], dtype=np.int64),
                "mode_id": mode_ids,
                "mode": mode_names,
                "final_state_id": fs_ids,
                "final_state": fs_names,
                "weight": np.asarray(sel_events["Weight"], dtype=np.float64),
                "scale_factor": scale_factor,
                "tgta": np.asarray(sel_events["tgta"], dtype=np.int64),
                "cos_lep": np.asarray(sel_events["CosLep"], dtype=np.float64),
                "muon_p": np.asarray(ak.fill_none(ak.firsts(muons["p"]), np.nan), dtype=np.float64),
                "muon_cos_theta": np.asarray(ak.fill_none(ak.firsts(muons["cos_theta"]), np.nan), dtype=np.float64),
                "muon_phi": np.asarray(ak.fill_none(ak.firsts(muons["phi"]), np.nan), dtype=np.float64),
                "proton_p": np.asarray(ak.fill_none(ak.firsts(protons["p"]), np.nan), dtype=np.float64),
                "proton_cos_theta": np.asarray(ak.fill_none(ak.firsts(protons["cos_theta"]), np.nan), dtype=np.float64),
                "proton_phi": np.asarray(ak.fill_none(ak.firsts(protons["phi"]), np.nan), dtype=np.float64),
                "muon_p_T": tki["muon_p_T"],
                "proton_p_T": tki["proton_p_T"],
                "delta_p_T": tki["delta_p_T"],
                "delta_phi_T": tki["delta_phi_T"],
                "delta_alpha_T": tki["delta_alpha_T"],
                "n_protons": np.asarray(sel_objects["n_protons"], dtype=np.int64),
                "n_veto_protons": np.asarray(sel_objects["n_veto_protons"], dtype=np.int64),
                "n_ch_pions": np.asarray(sel_objects["n_ch_pions"], dtype=np.int64),
                "n_pi0": np.asarray(sel_objects["n_pi0"], dtype=np.int64),
                "n_heavy_mesons": np.asarray(sel_objects["n_heavy_mesons"], dtype=np.int64),
            }
        )

    # Run loading, object selection, mode classification, event selection, and TKI reconstruction.
    def run(self, input_paths: Sequence[str | Path]) -> pd.DataFrame:
        """Load input files, normalize scale_factor, apply selections, print summary, and return DataFrame."""
        events = self.load_events(input_paths)
        n_total = len(events)
        if n_total == 0:
            self.last_n_eff = 1.0
            print("[SELECTION] total=0 | selected=0 (0.00%)")
            return self.build_dataframe(events, {}, np.array([], dtype=np.int64), {})

        n_eff = self._compute_n_eff(events, len(input_paths))
        self.last_n_eff = n_eff
        objects = self.select_objects(events)
        modes = self.classify_mode(events["Mode"])
        final_states = self.classify_final_state(events)
        mask = self.select_events(events, objects)

        self.print_selection_summary(events, objects, modes, final_states, mask)
        print(f"[NORM] n_files_input={len(input_paths)} | n_eff={n_eff:.4f} (EVT={self.last_evt_int:.4g}, FLUX={self.last_flux_int:.4g})")

        mask_np = np.asarray(mask, dtype=bool)
        selected_events = events[mask]
        selected_objects = {name: col[mask] for name, col in objects.items()}
        selected_modes = modes[mask_np]
        selected_final_states = final_states[mask_np]
        n_selected_events = len(selected_events)
        tki = self.reconstruct_tki(selected_objects)

        df = self.build_dataframe(
            selected_events,
            selected_objects,
            selected_modes,
            tki,
            n_eff=n_eff,
            sel_final_states=selected_final_states,
        )
        print(f"[DONE] total={n_total:,} | selected={n_selected_events:,}")
        return df
