#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FeLoBAL training pipeline 

Scientific goal: high-completeness FeLoBAL discovery in large quasar samples.

Key design:
  1) intrinsic QSO PCA basis is trained ONLY on confirmed nonBAL spectra;
  2) PCA training itself has no SMC reddening parameter;
  3) every target spectrum is reconstructed with PCA x SMC, where E(B-V)>=0 is
     only a nuisance continuum-fit parameter;
  4) E(B-V), redshift, survey, coverage and continuum-fit score are NOT ML features;
  5) primary classifier is FeLoBAL vs rest; four-class XGBoost is auxiliary;
  6) repeated observations of one physical QSO stay in the same split;
  7) search thresholds are reported at fixed FeLoBAL recall targets;
  8) defaults to the validated 40-feature model;
  9) predictions/errors can be visually re-reviewed using the five-column TXT.

Run with --preflight-only to audit labels without opening spectrum FITS files.
Input: PATH SURVEY Z LABEL, with labels 0/1/2/3 = nonBAL/HiBAL/LoBAL/FeLoBAL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
try:
    from astropy.io import fits
except ImportError:
    # Label-audit preflight does not require FITS access.
    fits = None
from scipy.ndimage import median_filter
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
from xgboost import XGBClassifier

C_KMS = 299792.458
RANDOM_STATE = None  # Draw a new seed when a Config is created without an explicit seed.


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

def default_run_seed() -> int:
    if RANDOM_STATE is None:
        return int(np.random.default_rng().integers(0, 2**31 - 1))
    return int(RANDOM_STATE)


@dataclass
class Config:
    # A single broad rest-frame PCA preserves continuum colour/slope, which is
    # required for a meaningful PCA x SMC reconstruction.
    rest_min: float = 1300.0
    rest_max: float = 3100.0  #2900
    grid_step: float = 1.0

    # PCA basis: training nonBAL quasars only, with NO intrinsic reddening term.
    min_pca_training_coverage: float = 0.80
    min_pca_examples: int = 50
    pca_components: int = 8
    pca_training_max: int = 5000

    # Target continuum reconstruction.
    max_interp_gap_angstrom: float = 8.0  # rest-frame gap threshold; preserve invalid regions
    min_template_coverage: float = 0.70
    min_fit_pixels: int = 80  #120
    min_fit_span_angstrom: float = 300.0
    continuum_clip_low: float = 0.82
    continuum_clip_high: float = 3.0#2.50
    continuum_max_iter: int = 4

    # SMC reddening is ONLY a nuisance parameter in continuum reconstruction.
    # It is explicitly excluded from the machine-learning feature list.
    smc_ebv_min: float = 0.0
    smc_ebv_max: float = 0.50          # primary/default search range
    smc_ebv_step: float = 0.025

    # when the primary solution lands on the red E(B-V) boundary, or when the
    # primary grid has no valid solution.  This avoids giving every normal QSO
    # an unnecessarily large reddening/PCA degeneracy space.
    smc_ebv_extended_max: float = 1.00
    smc_ebv_extend_trigger_steps: float = 0.5
    smc_ebv_extension_min_improvement: float = 0.0

    use_fe_joint_features: bool = False

    # Absorption-template matching.
    match_vmin: float = -45000.0
    match_vmax: float = 15000.0
    match_dv: float = 500.0
    match_sigma_kms: float = 1800.0

    # Source-group split prevents repeated spectra of the same QSO from
    # leaking across train/validation/test.
    random_state: int = field(default_factory=default_run_seed)
    test_fraction: float = 0.15
    val_fraction: float = 0.15
    source_match_arcsec: float = 2.0

    # Compact XGBoost models. The binary FeLoBAL-vs-rest model is primary;
    # four-class output is retained only as an auxiliary diagnostic.
    xgb_n_estimators: int = 1000
    xgb_early_stopping_rounds: int = 40
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.04
    xgb_subsample: float = 0.85
    xgb_colsample_bytree: float = 0.85
    xgb_min_child_weight: float = 2.0
    xgb_reg_lambda: float = 2.0
    xgb_reg_alpha: float = 0.0
    n_jobs: int = 12

    # LoBAL is the most important hard-negative class for FeLoBAL search.
    lobal_hard_negative_factor: float = 1.0

    # Candidate thresholds are selected by FeLoBAL recall, not maximum accuracy.
    recall_targets: Tuple[float, ...] = (0.90, 0.95, 0.97, 0.98)


DIAG_REGIONS = {
    "SIIV": (1350.0, 1460.0),
    "CIV": (1400.0, 1620.0),
    "ALIII": (1800.0, 1890.0),
    "FEIII": (1870.0, 1980.0),
    "FEII_UV23": (2250.0, 2445.0),
    "FEII_UV1": (2500.0, 2680.0),
    "MGII": (2650.0, 2900.0),
}

MATCH_TEMPLATES = {
    "CIV": [1548.20, 1550.77],
    "ALIII": [1854.72, 1862.79],
    "FEIII": [1895.46, 1914.06, 1926.30],
    "FEII_UV23": [2344.21, 2374.46, 2382.76],
    "FEII_UV1": [2586.65, 2600.17],
    "MGII": [2796.35, 2803.53],
}

# -----------------------------------------------------------------------------
# Spectrum I/O
# -----------------------------------------------------------------------------

@dataclass
class Spectrum:
    wave: np.ndarray
    flux: np.ndarray
    ivar: np.ndarray
    mask: np.ndarray
    ra: float = np.nan
    dec: float = np.nan
    quality_note: str = ""


def _first_existing(names: Sequence[str], available: Sequence[str]) -> Optional[str]:
    amap = {str(x).upper(): str(x) for x in available}
    for n in names:
        if n.upper() in amap:
            return amap[n.upper()]
    return None


COORDINATE_KEYS_BY_SURVEY = {
    "SDSS": ("PLUG_RA", "PLUG_DEC"),
    "BOSS": ("PLUG_RA", "PLUG_DEC"),
    "DESI": ("RA", "DEC"),
}


def _extract_ra_dec_from_hdul(hdul: fits.HDUList, survey: str) -> Tuple[float, float]:
    """Read a valid target-coordinate pair using the survey's FITS fields."""
    ra_key, dec_key = COORDINATE_KEYS_BY_SURVEY[str(survey).strip().upper()]

    def parse_pair(ra_value, dec_value) -> Optional[Tuple[float, float]]:
        try:
            ra, dec = float(ra_value), float(dec_value)
        except (TypeError, ValueError, OverflowError):
            return None
        if 0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0:
            return ra, dec
        return None

    # SDSS/BOSS RA and DEC can be telescope pointing coordinates.
    for hdu in hdul:
        hdr = hdu.header
        coords = parse_pair(hdr.get(ra_key), hdr.get(dec_key))
        if coords is not None:
            return coords

    # Also accept the same fields in a table with one unambiguous position.
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        names = getattr(data, "names", None)
        if data is None or names is None or len(data) == 0:
            continue
        ra_col = _first_existing((ra_key,), names)
        dec_col = _first_existing((dec_key,), names)
        if not ra_col or not dec_col:
            continue
        ra_values, dec_values = np.ravel(data[ra_col]), np.ravel(data[dec_col])
        if ra_values.size == 0 or ra_values.size != dec_values.size:
            continue
        if np.all(ra_values == ra_values[0]) and np.all(dec_values == dec_values[0]):
            coords = parse_pair(ra_values[0], dec_values[0])
            if coords is not None:
                return coords

    return np.nan, np.nan


def read_metadata(path: str, survey: str) -> Tuple[float, float]:
    """Read only RA/Dec for source grouping; failure returns NaN, NaN."""
    try:
        with fits.open(path, memmap=True) as hdul:
            return _extract_ra_dec_from_hdul(hdul, survey)
    except Exception:
        return np.nan, np.nan


# SDSS DR16 SPPIXMASK bits.  Only the specified serious *pixel-level* flags
# are used for the hard mask.  Fiber-level flags (bits 0-15) and warning bits
# such as NEARBADPIXEL/PARTIALREJECT must not invalidate every pixel.
# Reference: https://www.sdss4.org/dr16/algorithms/bitmasks/
# (FULLREJECT=18, NOSKY=22, BRIGHTSKY=23, BADFLUXFACTOR=26).
SDSS_HARD_PIXEL_BITS = (18, 22, 23, 26)
SDSS_HARD_PIXEL_BITMASK = sum(1 << bit for bit in SDSS_HARD_PIXEL_BITS)


def sdss_sppixmask_to_bad(raw_bits: np.ndarray) -> np.ndarray:
    """Return bool bad-pixel mask from SDSS/BOSS DR16 SPPIXMASK bitfield.

    Treat only designated pixel-level serious flags as fatal; finite IVAR > 0
    is checked separately by _clean_spectrum().  Do *not* use on DESI MASK.
    """
    bits = np.asarray(raw_bits)
    if not np.issubdtype(bits.dtype, np.integer):
        raise ValueError(f"SPPIXMASK is not integer-valued: {bits.dtype}")
    bits = bits.astype(np.int64, copy=False)
    return (bits & SDSS_HARD_PIXEL_BITMASK) != 0


def _choose_mask_column(names: Sequence[str], survey: str) -> Tuple[Optional[str], str]:
    """Return column name and provenance for the appropriate survey mask."""
    if survey in ("SDSS", "BOSS"):
        # AND_MASK describes bad bits common to *all* component exposures.
        # OR_MASK is not a hard mask when AND_MASK is available.
        for aliases, label in (
            (["AND_MASK", "ANDMASK"], "sppixmask_and"),
            (["MASK", "PIXEL_MASK"], "sppixmask_generic"),
            (["OR_MASK", "ORMASK"], "sppixmask_or_fallback"),
        ):
            col = _first_existing(aliases, names)
            if col is not None:
                return col, label
        return None, "sppixmask_missing"
    col = _first_existing(
        ["MASK", "PIXEL_MASK", "AND_MASK", "ANDMASK", "OR_MASK", "ORMASK"],
        names,
    )
    return col, "desi_mask_nonzero" if col else "desi_mask_missing"


def _mask_for_survey(raw_mask: np.ndarray, survey: str) -> np.ndarray:
    if survey in ("SDSS", "BOSS"):
        return sdss_sppixmask_to_bad(raw_mask)
    # DESI: retain the original pipeline-specific nonzero MASK behavior.
    return np.asarray(raw_mask != 0, dtype=bool)


def _read_binary_table_spectrum(hdul: fits.HDUList, survey: str) -> Optional[Spectrum]:
    wave_names = ["WAVELENGTH", "WAVE", "LAMBDA", "LOGLAM", "LOG_LAM"]
    flux_names = ["FLUX", "SPEC", "SPECTRUM"]
    ivar_names = ["IVAR", "INVVAR", "INVERSE_VARIANCE"]
    err_names = ["ERROR", "ERR", "SIGMA", "FLUX_ERR"]

    ra, dec = _extract_ra_dec_from_hdul(hdul, survey)

    for hdu in hdul:
        data = getattr(hdu, "data", None)
        names = getattr(data, "names", None)
        if data is None or names is None or len(data) == 0:
            continue

        flux_col = _first_existing(flux_names, names)
        wave_col = _first_existing(wave_names, names)
        if not flux_col or not wave_col:
            continue

        try:
            flux = np.asarray(data[flux_col]).squeeze().astype(float)
            wave_raw = np.asarray(data[wave_col]).squeeze().astype(float)
        except Exception:
            continue

        if flux.ndim != 1 or wave_raw.ndim != 1 or len(flux) != len(wave_raw):
            continue

        if "LOG" in wave_col.upper():
            wave = np.power(10.0, wave_raw)
        else:
            wave = wave_raw

        ivar_col = _first_existing(ivar_names, names)
        err_col = _first_existing(err_names, names)
        note = ""
        if ivar_col:
            ivar = np.asarray(data[ivar_col]).squeeze().astype(float)
        elif err_col:
            err = np.asarray(data[err_col]).squeeze().astype(float)
            ivar = np.zeros_like(err, dtype=float)
            ok = np.isfinite(err) & (err > 0)
            ivar[ok] = 1.0 / err[ok] ** 2
            note = "ivar_from_error"
        else:
            # This fallback keeps the pipeline runnable, but S/N-based features
            # should not be trusted for such files.
            ivar = np.ones_like(flux, dtype=float)
            note = "missing_ivar_assumed_unity"

        mask_col, mask_policy = _choose_mask_column(names, survey)
        if mask_col is not None:
            raw_mask = np.asarray(data[mask_col]).squeeze()
            if raw_mask.shape != flux.shape:
                raise ValueError(
                    f"{survey} mask column {mask_col} shape {raw_mask.shape} "
                    f"does not match flux shape {flux.shape}"
                )
            mask = _mask_for_survey(raw_mask, survey)
        else:
            mask = np.zeros_like(flux, dtype=bool)
        note = ";".join(x for x in (note, mask_policy) if x)

        return Spectrum(wave=wave, flux=flux, ivar=ivar, mask=mask,
                        ra=ra, dec=dec, quality_note=note)
    return None




def _read_named_image_hdus(hdul: fits.HDUList, survey: str) -> Optional[Spectrum]:
    """Read spectra stored as separate image HDUs such as WAVELENGTH/FLUX/IVAR/MASK."""
    hmap = {str(hdu.name).upper(): hdu for hdu in hdul}

    def get_array(candidates):
        for name in candidates:
            h = hmap.get(name.upper())
            if h is not None and getattr(h, "data", None) is not None:
                arr = np.asarray(h.data).squeeze()
                if arr.ndim == 1:
                    return arr.astype(float), name.upper()
        return None, None

    wave, wname = get_array(["WAVELENGTH", "WAVE", "LAMBDA", "LOGLAM", "LOG_LAM"])
    flux, _ = get_array(["FLUX", "SPEC", "SPECTRUM"])
    if wave is None or flux is None or len(wave) != len(flux):
        return None

    if wname and "LOG" in wname:
        wave = np.power(10.0, wave)

    ivar, _ = get_array(["IVAR", "INVVAR", "INVERSE_VARIANCE"])
    note = ""
    if ivar is None:
        err, _ = get_array(["ERROR", "ERR", "SIGMA", "FLUX_ERR"])
        if err is not None and len(err) == len(flux):
            ivar = np.zeros_like(err)
            ok = np.isfinite(err) & (err > 0)
            ivar[ok] = 1.0 / err[ok] ** 2
            note = "ivar_from_error"
        else:
            ivar = np.ones_like(flux, dtype=float)
            note = "missing_ivar_assumed_unity"

    mask_name, mask_policy = _choose_mask_column(hmap.keys(), survey)
    mask_arr, _ = get_array([mask_name]) if mask_name else (None, None)
    if mask_arr is None:
        mask = np.zeros_like(flux, dtype=bool)
    else:
        if mask_arr.shape != flux.shape:
            raise ValueError(f"Image mask shape {mask_arr.shape} != flux {flux.shape}")
        # get_array casts masks to float; conversion to int64 here is safe
        # for standard 32-bit SPPIXMASK.  Preserve integer bits if needed.
        if survey in ("SDSS", "BOSS"):
            mask_arr = mask_arr.astype(np.int64)
        mask = _mask_for_survey(mask_arr, survey)
    note = ";".join(x for x in (note, mask_policy) if x)

    ra, dec = _extract_ra_dec_from_hdul(hdul, survey)
    return Spectrum(wave=wave, flux=flux, ivar=ivar, mask=mask,
                    ra=ra, dec=dec, quality_note=note)


def _read_image_spectrum_fallback(hdul: fits.HDUList) -> Optional[Spectrum]:
    """Fallback for older SDSS-like image spectra with logarithmic wavelength WCS."""
    hdu = hdul[0]
    data = getattr(hdu, "data", None)
    if data is None:
        return None
    arr = np.asarray(data)
    if arr.ndim != 2:
        return None

    # Try to orient as (nrow, npix).
    if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 10:
        arr = arr.T
    if arr.shape[0] < 1:
        return None

    hdr = hdu.header
    if "CRVAL1" not in hdr:
        return None
    cd = hdr.get("CD1_1", hdr.get("CDELT1", None))
    if cd is None:
        return None

    npix = arr.shape[1]
    axis = float(hdr["CRVAL1"]) + np.arange(npix) * float(cd)

    # Old SDSS spectra generally used log10(lambda) WCS when COEFF0/COEFF1
    # or a CRVAL1 around 3-4 is present.
    if np.nanmedian(axis) < 10:
        wave = np.power(10.0, axis)
    else:
        wave = axis

    flux = arr[0].astype(float)
    ivar = np.ones_like(flux, dtype=float)
    note = "legacy_image_fallback"

    # If a plausible uncertainty row exists, use it conservatively.
    if arr.shape[0] >= 3:
        candidate = np.abs(arr[2].astype(float))
        ok = np.isfinite(candidate) & (candidate > 0)
        if ok.sum() > 0.5 * len(candidate):
            med = np.nanmedian(candidate[ok])
            # Treat as sigma-like only if not obviously a mask/integer field.
            if np.isfinite(med) and med > 0 and med < 1e6:
                ivar = np.zeros_like(candidate)
                ivar[ok] = 1.0 / candidate[ok] ** 2
                note += ";ivar_from_row2_assumed_sigma"

    mask = np.zeros_like(flux, dtype=bool)
    ra, dec = _extract_ra_dec_from_hdul(hdul, "SDSS")
    return Spectrum(wave=wave, flux=flux, ivar=ivar, mask=mask,
                    ra=ra, dec=dec, quality_note=note)


def _clean_spectrum(spec: Spectrum) -> Spectrum:
    wave = np.asarray(spec.wave, dtype=float)
    flux = np.asarray(spec.flux, dtype=float)
    ivar = np.asarray(spec.ivar, dtype=float)
    mask = np.asarray(spec.mask, dtype=bool)

    n = min(len(wave), len(flux), len(ivar), len(mask))
    wave, flux, ivar, mask = wave[:n], flux[:n], ivar[:n], mask[:n]

    good = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar) & (wave > 0)
    wave, flux, ivar, mask = wave[good], flux[good], ivar[good], mask[good]

    order = np.argsort(wave)
    wave, flux, ivar, mask = wave[order], flux[order], ivar[order], mask[order]

    # Merge duplicate wavelengths by keeping the highest-ivar sample.
    if len(wave) > 1:
        unique_wave, first_idx = np.unique(wave, return_index=True)
        if len(unique_wave) != len(wave):
            keep = []
            for i, w in enumerate(unique_wave):
                if i + 1 < len(first_idx):
                    sl = slice(first_idx[i], first_idx[i + 1])
                else:
                    sl = slice(first_idx[i], len(wave))
                j = first_idx[i] + int(np.nanargmax(ivar[sl]))
                keep.append(j)
            keep = np.asarray(keep, dtype=int)
            wave, flux, ivar, mask = wave[keep], flux[keep], ivar[keep], mask[keep]

    # Invalid or zero inverse variance is treated as bad.
    mask = mask | (~np.isfinite(ivar)) | (ivar <= 0)
    ivar = np.where(mask, 0.0, ivar)

    return Spectrum(wave=wave, flux=flux, ivar=ivar, mask=mask,
                    ra=spec.ra, dec=spec.dec, quality_note=spec.quality_note)


def read_spectrum(path: str, survey: str) -> Spectrum:
    survey = str(survey).upper().strip()
    if survey not in {"SDSS", "BOSS", "DESI"}:
        raise ValueError(f"Unsupported SURVEY={survey!r}; expected SDSS/BOSS/DESI")

    with fits.open(path, memmap=True) as hdul:
        spec = _read_binary_table_spectrum(hdul, survey)
        if spec is None:
            spec = _read_named_image_hdus(hdul, survey)
        if spec is None and survey == "SDSS":
            spec = _read_image_spectrum_fallback(hdul)
        if spec is None:
            raise RuntimeError(
                f"Could not find a 1-D wavelength/flux spectrum in {path}. "
                "If your merged DESI format uses custom HDU/column names, add them "
                "to _read_binary_table_spectrum()."
            )
    return _clean_spectrum(spec)


# -----------------------------------------------------------------------------
# Input table and source grouping
# -----------------------------------------------------------------------------

def load_training_table(path: str, check_paths: bool = True) -> pd.DataFrame:
    # First try a header-aware read.
    try:
        df0 = pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
        if {"PATH", "SURVEY", "Z", "LABEL"}.issubset({c.upper() for c in df0.columns}):
            df0.columns = [c.upper() for c in df0.columns]
            df = df0[["PATH", "SURVEY", "Z", "LABEL"]].copy()
        else:
            raise ValueError
    except Exception:
        df = pd.read_csv(
            path, sep=r"\s+", comment="#", header=None,
            names=["PATH", "SURVEY", "Z", "LABEL"], engine="python"
        )

    df["PATH"] = df["PATH"].astype(str)
    df["SURVEY"] = df["SURVEY"].astype(str).str.upper().str.strip()
    df["Z"] = pd.to_numeric(df["Z"], errors="raise")
    df["LABEL"] = pd.to_numeric(df["LABEL"], errors="raise").astype(int)

    bad_survey = ~df["SURVEY"].isin(["SDSS", "BOSS", "DESI"])
    if bad_survey.any():
        raise ValueError(f"Unknown SURVEY values: {sorted(df.loc[bad_survey, 'SURVEY'].unique())}")
    bad_label = ~df["LABEL"].isin([0, 1, 2, 3])
    if bad_label.any():
        raise ValueError(f"LABEL must be 0/1/2/3; bad values: {sorted(df.loc[bad_label, 'LABEL'].unique())}")

    missing = [p for p in df["PATH"] if not os.path.exists(p)] if check_paths else []
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"{len(missing)} spectrum files do not exist. First examples:\n{preview}")

    return df.reset_index(drop=True)


def audit_exact_spectrum_labels(df: pd.DataFrame, outdir: Path,
                                policy: str = "exclude") -> tuple[pd.DataFrame, dict]:
    """Detect disagreements for the SAME spectral filename, not a source across epochs.

    policy 'exclude' removes all exact-filename rows with conflicting labels
    from this run only; user training TXT is never modified. All rows and their
    alternatives are stored in CSV for manual reassessment.
    """
    if policy not in {"exclude", "error", "keep"}:
        raise ValueError(f"Unknown conflict policy {policy!r}")
    src = df.copy().reset_index(drop=True)
    src["INPUT_ROW"] = np.arange(1, len(src) + 1, dtype=int)
    src["SPECTRUM_NAME"] = src["PATH"].map(lambda path: Path(str(path)).name)
    # Include survey to avoid accidental collisions of unrelated instruments.
    keycols = ["SURVEY", "SPECTRUM_NAME"]
    grp = src.groupby(keycols, sort=False, dropna=False)
    src["N_LABELS_EXACT_NAME"] = grp["LABEL"].transform("nunique")
    src["N_REPEATS_EXACT_NAME"] = grp["LABEL"].transform("size")
    conflicts = src[src["N_LABELS_EXACT_NAME"] > 1].copy()
    duplicates = src[src["N_REPEATS_EXACT_NAME"] > 1].copy()
    cols = ["INPUT_ROW", "PATH", "SPECTRUM_NAME", "SURVEY", "Z", "LABEL",
            "N_LABELS_EXACT_NAME", "N_REPEATS_EXACT_NAME"]
    conflicts[cols].to_csv(outdir / "exact_spectrum_label_conflicts.csv", index=False)
    duplicates[cols].to_csv(outdir / "exact_spectrum_duplicates.csv", index=False)
    conflicts[cols].iloc[:0 if policy != "exclude" else len(conflicts)].to_csv(
        outdir / "excluded_conflicting_spectra.csv", index=False)
    stats = {
        "input_rows": int(len(src)),
        "input_class_counts": {str(k): int((src.LABEL == k).sum()) for k in range(4)},
        "duplicated_spectrum_names": int(duplicates[keycols].drop_duplicates().shape[0]),
        "conflicting_spectrum_names": int(conflicts[keycols].drop_duplicates().shape[0]),
        "conflicting_rows": int(len(conflicts)),
        "conflict_policy": policy,
    }
    print("Label integrity audit:")
    print(f"  input: {len(src)} rows; duplicated exact spectra: "
          f"{stats['duplicated_spectrum_names']} filenames")
    print(f"  conflicting exact spectra: {stats['conflicting_spectrum_names']} "
          f"filenames / {len(conflicts)} rows")
    if len(conflicts):
        print(conflicts[cols].to_string(index=False, max_rows=20))
        if policy == "error":
            raise ValueError("Conflicting labels for identical spectrum; see "
                             f"{outdir / 'exact_spectrum_label_conflicts.csv'}")
        if policy == "exclude":
            src = src[src["N_LABELS_EXACT_NAME"] == 1].copy()
            print("  These contradictory exact-spectrum rows are excluded "
                  "from THIS training run (not removed from the source TXT).")
        else:
            print("  WARNING: contradictory labels were retained (--conflict-policy keep).")
    stats["effective_rows"] = int(len(src))
    stats["effective_class_counts"] = {str(k): int((src.LABEL == k).sum()) for k in range(4)}
    summary = pd.DataFrame([
        {"CLASS": k, "NAME": ("nonBAL", "HiBAL", "LoBAL", "FeLoBAL")[k],
         "ORIGINAL": stats["input_class_counts"][str(k)],
         "EFFECTIVE": stats["effective_class_counts"][str(k)]}
        for k in range(4)
    ])
    summary["EXCLUDED"] = summary["ORIGINAL"] - summary["EFFECTIVE"]
    summary.to_csv(outdir / "label_distribution_audit.csv", index=False)
    src[["PATH", "SURVEY", "Z", "LABEL"]].to_csv(
        outdir / "training_input_effective.txt", sep=" ", index=False,
        header=["PATH", "SURVEY", "Z", "LABEL"], float_format="%.8f"
    )
    return src[["PATH", "SURVEY", "Z", "LABEL"]].reset_index(drop=True), stats


def write_model_error_lists(pred: pd.DataFrame, outdir: Path, search_threshold: float) -> dict:
    """Export visual-review lists without changing any labels or source rows."""
    rows = pred.copy()
    wrong = rows[rows["CLASS_PRED_MULTI"].astype(int) != rows["LABEL"].astype(int)].copy()
    cols = ["PATH", "SURVEY", "Z", "LABEL", "CLASS_PRED_MULTI"]
    with (outdir / "label_mismatches.txt").open("w", encoding="utf-8") as f:
        f.write("# PATH SURVEY Z ORIGINAL_LABEL PREDICTED_LABEL\n")
        for r in wrong[cols].itertuples(index=False, name=None):
            f.write(f"{r[0]} {r[1]} {float(r[2]):.8f} {int(r[3])} {int(r[4])}\n")
    wrong.to_csv(outdir / "label_mismatches_audit.csv", index=False)
    # The high-recall search candidates are binary and can differ from argmax.
    tst = rows[rows["SPLIT"] == "test"].copy()
    tst["FE_TRUE"] = (tst["LABEL"] == 3).astype(int)
    tst["FE_SELECTED"] = (tst["P_FELOBAL_DIRECT"] >= search_threshold).astype(int)
    be = tst[tst.FE_TRUE != tst.FE_SELECTED].copy()
    be["ERROR_TYPE"] = np.where(be.FE_TRUE == 1, "FN", "FP")
    be.to_csv(outdir / "felobal_binary_test_errors_at_recall97.csv", index=False)
    wrong[wrong["SPLIT"] == "test"].to_csv(
        outdir / "label_mismatches_test_only.csv", index=False)
    return {
        "multiclass_mismatches_all_splits": int(len(wrong)),
        "multiclass_mismatches_train": int((wrong.SPLIT == "train").sum()),
        "multiclass_mismatches_val": int((wrong.SPLIT == "val").sum()),
        "multiclass_mismatches_test": int((wrong.SPLIT == "test").sum()),
        "binary_test_errors_at_validation_recall97_threshold": int(len(be)),
    }


def attach_source_groups(df: pd.DataFrame, match_arcsec: float) -> pd.DataFrame:
    ras, decs = [], []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Reading RA/Dec metadata"):
        ra, dec = read_metadata(row.PATH, row.SURVEY)
        ras.append(ra)
        decs.append(dec)
    out = df.copy()
    out["RA"] = ras
    out["DEC"] = decs

    valid = (np.isfinite(out["RA"].values) & np.isfinite(out["DEC"].values)
             & (out["RA"].values >= 0) & (out["RA"].values < 360)
             & (np.abs(out["DEC"].values) <= 90))
    group_ids = np.full(len(out), -1, dtype=int)

    if valid.sum() > 0:
        coords = np.deg2rad(np.c_[out.loc[valid, "DEC"].values,
                                 out.loc[valid, "RA"].values])
        eps = np.deg2rad(match_arcsec / 3600.0)
        labels = DBSCAN(eps=eps, min_samples=1, metric="haversine").fit_predict(coords)
        group_ids[valid] = labels
        next_id = labels.max() + 1
    else:
        next_id = 0

    # Every spectrum lacking coordinates becomes its own unique source group.
    for idx in np.where(~valid)[0]:
        group_ids[idx] = next_id
        next_id += 1

    # Exactly identical files MUST NOT be assigned to different splits, even
    # when RA/Dec are missing in their FITS headers. Merge source groups by
    # exact spectrum basename across identical-survey observations. No source
    # is deleted, and different filenames/epochs remain separate spectra.
    parent = {int(i): int(i) for i in np.unique(group_ids)}

    def root(i):
        i = int(i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        x, y = root(a), root(b)
        if x != y:
            parent[max(x, y)] = min(x, y)

    first_for_name = {}
    for i, (survey, path) in enumerate(zip(out["SURVEY"], out["PATH"])):
        key = (str(survey), Path(str(path)).name)
        if key in first_for_name:
            union(group_ids[i], group_ids[first_for_name[key]])
        else:
            first_for_name[key] = i
    group_ids = np.asarray([root(x) for x in group_ids], dtype=int)
    group_ids = pd.factorize(group_ids, sort=True)[0]
    out["SOURCE_GROUP_ID"] = group_ids.astype(int)
    out["COORDINATES_AVAILABLE"] = valid.astype(int)

    # Different epochs of the same QSO may legitimately have different BAL labels.
    # Source grouping is used ONLY for split isolation, never label reconciliation.
    return out


def group_stratified_split(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Split by physical source group, approximately stratified by source label.

    Any source represented by more than ten spectra is forced into the
    training split. All spectra belonging to that source remain together;
    none can enter validation or test.
    """
    force_train_min_spectra = 11  # strictly more than five spectra per source
    group_table = (
        df.groupby("SOURCE_GROUP_ID")
          .agg(
              LABEL=("LABEL", lambda x: int(pd.Series(x).mode().iloc[0])),
              N_SPECTRA=("PATH", "size"),
          )
          .reset_index()
    )

    forced = group_table[group_table["N_SPECTRA"] >= force_train_min_spectra]
    remaining = group_table[group_table["N_SPECTRA"] < force_train_min_spectra]

    forced_gids = forced["SOURCE_GROUP_ID"].to_numpy(dtype=int)
    gids = remaining["SOURCE_GROUP_ID"].to_numpy(dtype=int)

    if len(gids) < 3:
        raise RuntimeError(
            "Too few non-forced source groups remain for train/validation/test splitting."
        )

    # Keep the requested overall validation/test fractions where possible.
    # Since forced groups are added directly to training, the split fractions
    # among the remaining groups are scaled by the fraction of all groups that
    # remains available for random splitting.
    n_all = len(group_table)
    n_remaining = len(remaining)
    test_fraction_remaining = cfg.test_fraction * n_all / n_remaining
    val_fraction_remaining = cfg.val_fraction * n_all / n_remaining

    if test_fraction_remaining <= 0 or val_fraction_remaining <= 0 or (
        test_fraction_remaining + val_fraction_remaining >= 1
    ):
        raise RuntimeError(
            "The number of forced training sources leaves too few source groups "
            "to preserve the configured validation/test fractions. Reduce the "
            "forced-source threshold or revise the split fractions."
        )

    glabels = remaining["LABEL"].to_numpy(dtype=int)

    # First hold out test groups from the non-forced sources.
    try:
        g_trainval, g_test = train_test_split(
            gids,
            test_size=test_fraction_remaining,
            random_state=cfg.random_state,
            stratify=glabels,
        )
    except ValueError:
        warnings.warn(
            "Stratified group split failed for test allocation; "
            "using an unstratified split."
        )
        g_trainval, g_test = train_test_split(
            gids, test_size=test_fraction_remaining,
            random_state=cfg.random_state
        )

    tv_table = remaining[remaining["SOURCE_GROUP_ID"].isin(g_trainval)]
    rel_val = val_fraction_remaining / (1.0 - test_fraction_remaining)
    try:
        g_train_random, g_val = train_test_split(
            tv_table["SOURCE_GROUP_ID"].to_numpy(dtype=int),
            test_size=rel_val,
            random_state=cfg.random_state + 1,
            stratify=tv_table["LABEL"].to_numpy(dtype=int),
        )
    except ValueError:
        warnings.warn(
            "Stratified group split failed for validation allocation; "
            "using an unstratified split."
        )
        g_train_random, g_val = train_test_split(
            tv_table["SOURCE_GROUP_ID"].to_numpy(dtype=int),
            test_size=rel_val,
            random_state=cfg.random_state + 1,
        )

    # Forced sources and randomly assigned training sources both go to train.
    g_train = np.concatenate([forced_gids, np.asarray(g_train_random, dtype=int)])
    split_map = {int(g): "train" for g in g_train}
    split_map.update({int(g): "val" for g in g_val})
    split_map.update({int(g): "test" for g in g_test})

    out = df.copy()
    out["SOURCE_N_SPECTRA"] = out["SOURCE_GROUP_ID"].map(
        group_table.set_index("SOURCE_GROUP_ID")["N_SPECTRA"]
    ).astype(int)
    out["FORCED_TRAIN_SOURCE"] = (
        out["SOURCE_N_SPECTRA"] >= force_train_min_spectra
    ).astype(int)
    out["SPLIT"] = out["SOURCE_GROUP_ID"].map(split_map)

    # Defensive integrity check: every spectrum from a forced source is train.
    bad_forced = out[
        (out["FORCED_TRAIN_SOURCE"] == 1) & (out["SPLIT"] != "train")
    ]
    if len(bad_forced):
        raise RuntimeError(
            f"Internal split error: {len(bad_forced)} spectra from forced sources "
            "were not assigned to training."
        )

    n_forced_groups = int(len(forced))
    n_forced_spectra = int(forced["N_SPECTRA"].sum()) if n_forced_groups else 0
    print(
        f"Forced into training: {n_forced_groups} sources "
        f"({n_forced_spectra} spectra; source multiplicity >= {force_train_min_spectra})."
    )
    return out




# -----------------------------------------------------------------------------
# Rest-frame resampling and PCA x SMC pseudo-continuum
# -----------------------------------------------------------------------------

@dataclass
class GlobalPCAModel:
    grid: np.ndarray
    pca: PCA
    fill_median: np.ndarray


def make_grid(lo: float, hi: float, step: float) -> np.ndarray:
    return np.arange(lo, hi + 0.5 * step, step, dtype=float)


def observed_to_rest(spec: Spectrum, z: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wave_rest = spec.wave / (1.0 + float(z))
    return wave_rest, spec.flux, spec.ivar, spec.mask


def resample_to_grid(
    wave_rest: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    mask: np.ndarray,
    grid: np.ndarray,
    max_gap_angstrom: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Interpolate only between consecutive ORIGINAL pixels. Removing masked pixels
    # before interpolation would bridge bad-pixel gaps and fabricate broad troughs.
    good_wave = np.isfinite(wave_rest) & (wave_rest > 0)
    if good_wave.sum() < 3:
        return np.full_like(grid, np.nan), np.zeros_like(grid), np.zeros_like(grid, dtype=bool)
    x = np.asarray(wave_rest[good_wave], float)
    y = np.asarray(flux[good_wave], float)
    iv = np.asarray(ivar[good_wave], float)
    bad = np.asarray(mask[good_wave], bool) | ~np.isfinite(y) | ~np.isfinite(iv) | (iv <= 0)
    order = np.argsort(x)
    x, y, iv, bad = x[order], y[order], iv[order], bad[order]
    # Duplicate wavelengths: keep the valid pixel with highest inverse variance.
    if np.any(np.diff(x) == 0):
        chosen = []
        for _, inds in ((v, np.where(x == v)[0]) for v in np.unique(x)):
            ok = inds[~bad[inds]]
            chosen.append(int(ok[np.argmax(iv[ok])]) if len(ok) else int(inds[0]))
        x, y, iv, bad = x[chosen], y[chosen], iv[chosen], bad[chosen]
    yg = np.full_like(grid, np.nan, dtype=float)
    wg = np.zeros_like(grid, dtype=float)
    if len(x) < 2:
        return yg, wg, np.zeros_like(grid, dtype=bool)
    max_gap = max_gap_angstrom
    j = np.searchsorted(x, grid, side="right") - 1
    j = np.clip(j, 0, len(x)-2)
    left, right = x[j], x[j+1]
    gap = right-left
    valid = ((grid >= x[0]) & (grid <= x[-1]) & (gap > 0)
             & (gap <= max_gap) & (~bad[j]) & (~bad[j+1]))
    alpha = np.zeros_like(grid)
    alpha[valid] = (grid[valid]-left[valid])/gap[valid]
    yg[valid] = (1-alpha[valid])*y[j[valid]] + alpha[valid]*y[j[valid]+1]
    wg[valid] = (1-alpha[valid])*iv[j[valid]] + alpha[valid]*iv[j[valid]+1]
    valid &= np.isfinite(yg) & np.isfinite(wg) & (wg > 0)
    yg[~valid] = np.nan
    wg[~valid] = 0.0
    return yg, wg, valid


def robust_scale(y: np.ndarray, valid: np.ndarray) -> float:
    vals = y[valid & np.isfinite(y)]
    if len(vals) < 10:
        return np.nan
    s = np.nanpercentile(vals, 70.0)
    if not np.isfinite(s) or abs(s) < 1e-30:
        s = np.nanmedian(np.abs(vals))
    return float(s) if np.isfinite(s) and abs(s) > 1e-30 else np.nan


def smc_k_lambda_prevot(wave_angstrom: np.ndarray) -> np.ndarray:
    """
    SMC-like UV/optical extinction law used only for continuum reconstruction.

    Prevot-style parameterization:
        A_lambda / E(B-V) = 1.39 * lambda_micron^(-1.2)

    E(B-V) is a nuisance fit parameter only. It is NEVER passed to XGBoost.
    """
    lam_um = np.asarray(wave_angstrom, dtype=float) / 1.0e4
    lam_um = np.clip(lam_um, 0.10, 3.0)
    return 1.39 * lam_um ** (-1.2)


def smc_attenuation(wave_angstrom: np.ndarray, ebv: float) -> np.ndarray:
    k = smc_k_lambda_prevot(wave_angstrom)
    return 10.0 ** (-0.4 * float(ebv) * k)


def fit_continuum_pca_model(df: pd.DataFrame, cfg: Config) -> GlobalPCAModel:
    """
    Train ONE broad intrinsic-QSO PCA basis from training nonBAL spectra only.

    No SMC reddening is applied to the nonBAL spectra used to build the PCA.
    A single scalar normalization is used so broad continuum colour is retained.
    """
    train_nonbal = df[(df["SPLIT"] == "train") & (df["LABEL"] == 0)].copy()
    if len(train_nonbal) == 0:
        raise RuntimeError("No LABEL=0 spectra in training split for continuum PCA.")

    grid = make_grid(cfg.rest_min, cfg.rest_max, cfg.grid_step)
    rows: List[np.ndarray] = []
    rng = np.random.default_rng(cfg.random_state)
    order = np.arange(len(train_nonbal))
    rng.shuffle(order)
    sub = train_nonbal.iloc[order[:cfg.pca_training_max]]

    for _, r in tqdm(sub.iterrows(), total=len(sub), desc="Global nonBAL PCA basis"):
        try:
            spec = read_spectrum(r.PATH, r.SURVEY)
            wr, f, iv, m = observed_to_rest(spec, r.Z)
            yg, _, valid = resample_to_grid(wr, f, iv, m, grid, cfg.max_interp_gap_angstrom)
            if valid.mean() < cfg.min_pca_training_coverage:
                continue
            scale = robust_scale(yg, valid)
            if not np.isfinite(scale):
                continue
            rows.append(yg / scale)
        except Exception:
            continue

    if len(rows) < cfg.min_pca_examples:
        raise RuntimeError(
            f"Only {len(rows)} suitable training nonBAL spectra cover >= "
            f"{cfg.min_pca_training_coverage:.2f} of {cfg.rest_min:.0f}-{cfg.rest_max:.0f} A; "
            f"need at least {cfg.min_pca_examples}. Lower --min-pca-coverage only if necessary."
        )

    X = np.vstack(rows)
    fill = np.nanmedian(X, axis=0)
    gmed = np.nanmedian(X)
    fill = np.where(np.isfinite(fill), fill, gmed)
    bad = np.where(~np.isfinite(X))
    X[bad] = fill[bad[1]]

    ncomp = min(cfg.pca_components, X.shape[0] - 1, X.shape[1] - 1)
    pca = PCA(n_components=ncomp, svd_solver="randomized", random_state=cfg.random_state)
    pca.fit(X)
    print(f"Global PCA: {len(X)} nonBAL spectra, {len(grid)} pixels, ncomp={ncomp}")
    return GlobalPCAModel(grid=grid, pca=pca, fill_median=fill)


def _fit_linear_pca_at_ebv(
    y: np.ndarray,
    ivar: np.ndarray,
    valid: np.ndarray,
    model: GlobalPCAModel,
    cfg: Config,
    ebv: float,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, Dict[str, object]]:
    """
    For fixed E(B-V), solve a weighted linear PCA fit with iterative BAL masking.
    """
    grid = model.grid
    atten = smc_attenuation(grid, ebv)
    mean = model.pca.mean_
    comps = model.pca.components_
    basis = np.vstack([mean, comps])  # (1+ncomp, npix)
    required = max(cfg.min_fit_pixels, basis.shape[0] + 20)

    diag: Dict[str, object] = {
        "EBV_TRIAL": float(ebv),
        "N_INITIAL": 0,
        "N_WEIGHTED": 0,
        "N_AFTER_CLIP_1": -1,
        "N_AFTER_CLIP_2": -1,
        "N_AFTER_CLIP_3": -1,
        "N_AFTER_CLIP_4": -1,
        "N_FINAL": 0,
        "FIT_STATUS": "UNSET",
        "LSTSQ_FAILED": 0,
    }

    fitmask = valid & np.isfinite(y) & np.isfinite(ivar) & (ivar > 0) & (atten > 0)
    diag["N_INITIAL"] = int(fitmask.sum())
    if fitmask.sum() < required:
        diag["FIT_STATUS"] = "INSUFFICIENT_INITIAL_PIXELS"
        n = len(grid)
        return np.full(n, np.nan), np.zeros(basis.shape[0]), np.inf, fitmask, diag

    beta = np.zeros(basis.shape[0], dtype=float)
    model_obs = np.full(len(grid), np.nan)

    for it in range(cfg.continuum_max_iter):
        idx = np.where(fitmask)[0]
        y_dered = y[idx] / atten[idx]
        A = basis[:, idx].T

        # Error propagation after division by attenuation:
        # ivar_dered = ivar * attenuation^2.
        w = np.sqrt(np.clip(ivar[idx] * atten[idx] ** 2, 0, np.inf))
        finite_w = np.isfinite(w) & (w > 0)
        diag["N_WEIGHTED"] = int(finite_w.sum())
        if finite_w.sum() < basis.shape[0] + 20:
            diag["FIT_STATUS"] = "INSUFFICIENT_WEIGHTED_PIXELS"
            break

        cap = np.nanpercentile(w[finite_w], 95)
        w = np.where(finite_w, np.minimum(w, cap), 0.0)
        Aw = A * w[:, None]
        bw = y_dered * w

        try:
            beta, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        except np.linalg.LinAlgError:
            diag["LSTSQ_FAILED"] = 1
            diag["FIT_STATUS"] = "LSTSQ_FAILED"
            break

        intrinsic = beta @ basis
        model_obs = intrinsic * atten
        good_model = np.isfinite(model_obs) & (model_obs > 0)

        ratio = np.full(len(grid), np.nan)
        use = valid & good_model
        ratio[use] = y[use] / model_obs[use]

        newmask = (
            valid & good_model & np.isfinite(ratio)
            & (ratio > cfg.continuum_clip_low)
            & (ratio < cfg.continuum_clip_high)
        )
        diag[f"N_AFTER_CLIP_{it + 1}"] = int(newmask.sum())

        if newmask.sum() < required:
            diag["FIT_STATUS"] = f"CLIPPING_COLLAPSE_ITER{it + 1}"
            return np.full(len(grid), np.nan), beta, np.inf, fitmask, diag

        if np.array_equal(newmask, fitmask):
            fitmask = newmask
            diag["FIT_STATUS"] = f"CONVERGED_ITER{it + 1}"
            break

        fitmask = newmask
    else:
        diag["FIT_STATUS"] = "MAX_ITER_REACHED"

    if str(diag["FIT_STATUS"]).startswith(("INSUFFICIENT_", "LSTSQ_FAILED", "CLIPPING_COLLAPSE")):
        return np.full(len(grid), np.nan), beta, np.inf, fitmask, diag
    good = fitmask & np.isfinite(model_obs) & (model_obs > 0)
    diag["N_FINAL"] = int(good.sum())
    if good.sum() < required:
        if diag["FIT_STATUS"] in ("UNSET", "MAX_ITER_REACHED"):
            diag["FIT_STATUS"] = "INSUFFICIENT_FINAL_PIXELS"
        return np.full(len(grid), np.nan), beta, np.inf, fitmask, diag

    resid = y[good] - model_obs[good]
    chi = resid * np.sqrt(np.clip(ivar[good], 0, np.inf))
    chi2_red = float(np.nanmedian(chi ** 2))
    if not np.isfinite(chi2_red):
        diag["FIT_STATUS"] = "NONFINITE_FIT_SCORE"
        return np.full(len(grid), np.nan), beta, np.inf, fitmask, diag

    if not str(diag["FIT_STATUS"]).startswith("CONVERGED"):
        diag["FIT_STATUS"] = "SUCCESS_" + str(diag["FIT_STATUS"])
    return model_obs, beta, chi2_red, fitmask, diag


def reconstruct_pca_smc(
    y: np.ndarray,
    ivar: np.ndarray,
    valid: np.ndarray,
    model: GlobalPCAModel,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, Dict[str, object]]:
    """
    Reconstruct one spectrum with PCA x SMC.

    ------------
    1. Preserve detailed failure diagnostics instead of collapsing all failures
       into one generic RuntimeError.
    2. Search the original E(B-V)=0--0.5 range first.
    3. Only if the best primary solution is at the red boundary, or if the
       primary range has no valid solution, extend the grid up to
       smc_ebv_extended_max (default 1.0).
    4. E(B-V), extension flags and all diagnostics remain nuisance/QA quantities
       and are explicitly excluded from XGBoost features.
    """
    n = len(model.grid)
    idx = np.where(valid & np.isfinite(y) & np.isfinite(ivar) & (ivar > 0))[0]

    diag: Dict[str, object] = {
        "PCA_SMC_STATUS": "UNSET",
        "N_VALID_INITIAL": int(len(idx)),
        "REST_SPAN_VALID": np.nan,
        "EBV_PRIMARY_MAX": float(cfg.smc_ebv_max),
        "EBV_EXTENDED_MAX": float(cfg.smc_ebv_extended_max),
        "EBV_EXTENDED": 0,
        "EBV_AT_PRIMARY_BOUNDARY": 0,
        "EBV_AT_FINAL_BOUNDARY": 0,
        "EBV_PRIMARY_BEST": np.nan,
        "SCORE_PRIMARY_BEST": np.inf,
        "N_FIT_PRIMARY_BEST": 0,
        "BEST_TRIAL_STATUS": "",
        "N_AFTER_CLIP_1": -1,
        "N_AFTER_CLIP_2": -1,
        "N_AFTER_CLIP_3": -1,
        "N_AFTER_CLIP_4": -1,
    }

    if len(idx) < cfg.min_fit_pixels:
        diag["PCA_SMC_STATUS"] = "INSUFFICIENT_INITIAL_PIXELS"
        return (np.full(n, np.nan), np.full(n, np.nan), np.zeros(n),
                np.nan, np.inf, 0, diag)

    span = float(model.grid[idx[-1]] - model.grid[idx[0]])
    diag["REST_SPAN_VALID"] = span

    # If only a very narrow wavelength span exists, reddening and intrinsic

    if span < cfg.min_fit_span_angstrom:
        primary_grid = np.array([0.0])
    else:
        primary_grid = np.arange(
            cfg.smc_ebv_min,
            cfg.smc_ebv_max + 0.5 * cfg.smc_ebv_step,
            cfg.smc_ebv_step,
        )

    def search_grid(ebv_grid):
        best_local = None
        last_failure = None
        for ebv_trial in ebv_grid:
            mflux, beta, score, fitmask, fdiag = _fit_linear_pca_at_ebv(
                y, ivar, valid, model, cfg, float(ebv_trial)
            )
            if not np.isfinite(score):
                last_failure = fdiag
                continue
            item = (float(score), float(ebv_trial), mflux, fitmask, fdiag)
            if best_local is None or item[0] < best_local[0]:
                best_local = item
        return best_local, last_failure

    primary_best, primary_failure = search_grid(primary_grid)

    if primary_best is not None:
        pscore, pebv, pmflux, pfitmask, pfdiag = primary_best
        diag["EBV_PRIMARY_BEST"] = pebv
        diag["SCORE_PRIMARY_BEST"] = pscore
        diag["N_FIT_PRIMARY_BEST"] = int(pfitmask.sum())

    # Boundary trigger: within half a grid step of the original red limit.
    trigger_tol = cfg.smc_ebv_extend_trigger_steps * cfg.smc_ebv_step
    primary_at_boundary = (
        primary_best is not None
        and span >= cfg.min_fit_span_angstrom
        and primary_best[1] >= cfg.smc_ebv_max - trigger_tol
    )
    diag["EBV_AT_PRIMARY_BOUNDARY"] = int(primary_at_boundary)

    need_extension = (
        span >= cfg.min_fit_span_angstrom
        and cfg.smc_ebv_extended_max > cfg.smc_ebv_max
        and (primary_best is None or primary_at_boundary)
    )

    extended_best = None
    extended_failure = None
    if need_extension:
        diag["EBV_EXTENDED"] = 1
        ext_start = cfg.smc_ebv_max + cfg.smc_ebv_step
        extended_grid = np.arange(
            ext_start,
            cfg.smc_ebv_extended_max + 0.5 * cfg.smc_ebv_step,
            cfg.smc_ebv_step,
        )
        if len(extended_grid):
            extended_best, extended_failure = search_grid(extended_grid)

    # Select the best valid solution.  An extended solution must genuinely
    # improve the robust score by at least the configured amount.
    best = primary_best
    if extended_best is not None:
        if best is None or extended_best[0] < best[0] - cfg.smc_ebv_extension_min_improvement:
            best = extended_best

    if best is None:
        fdiag = extended_failure or primary_failure or {}
        diag["PCA_SMC_STATUS"] = str(fdiag.get("FIT_STATUS", "NO_VALID_EBV_SOLUTION"))
        for k in ("N_AFTER_CLIP_1", "N_AFTER_CLIP_2", "N_AFTER_CLIP_3", "N_AFTER_CLIP_4"):
            if k in fdiag:
                diag[k] = int(fdiag[k])
        return (np.full(n, np.nan), np.full(n, np.nan), np.zeros(n),
                np.nan, np.inf, 0, diag)

    score, ebv, model_flux, fitmask, best_diag = best
    diag["BEST_TRIAL_STATUS"] = str(best_diag.get("FIT_STATUS", ""))
    for k in ("N_AFTER_CLIP_1", "N_AFTER_CLIP_2", "N_AFTER_CLIP_3", "N_AFTER_CLIP_4"):
        diag[k] = int(best_diag.get(k, -1))

    diag["EBV_AT_FINAL_BOUNDARY"] = int(
        diag["EBV_EXTENDED"] == 1
        and ebv >= cfg.smc_ebv_extended_max - trigger_tol
    )

    good_model = np.isfinite(model_flux) & (model_flux > 0)
    if good_model.sum() < cfg.min_fit_pixels:
        diag["PCA_SMC_STATUS"] = "INSUFFICIENT_POSITIVE_MODEL_PIXELS"
        return (np.full(n, np.nan), np.full(n, np.nan), np.zeros(n),
                ebv, score, int(fitmask.sum()), diag)

    floor = max(np.nanpercentile(model_flux[good_model], 5) * 0.1, 1e-30)
    model_flux = np.where(good_model, model_flux, floor)

    fnorm = np.full(n, np.nan)
    fnorm[valid] = y[valid] / model_flux[valid]
    ivnorm = np.zeros(n, dtype=float)
    ivnorm[valid] = ivar[valid] * model_flux[valid] ** 2

    if np.isfinite(fnorm).sum() < 20:
        diag["PCA_SMC_STATUS"] = "INSUFFICIENT_NORMALIZED_PIXELS"
    else:
        diag["PCA_SMC_STATUS"] = "SUCCESS"

    return model_flux, fnorm, ivnorm, ebv, score, int(fitmask.sum()), diag


# -----------------------------------------------------------------------------
# Compact FeLoBAL-oriented feature extraction
# -----------------------------------------------------------------------------

def contiguous_true_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    x = np.r_[False, mask, False].astype(int)
    d = np.diff(x)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts, ends))


def region_features(grid: np.ndarray, fnorm: np.ndarray, ivnorm: np.ndarray,
                    lo: float, hi: float, prefix: str) -> Dict[str, float]:
    sel = (grid >= lo) & (grid <= hi)
    valid = sel & np.isfinite(fnorm) & np.isfinite(ivnorm) & (ivnorm > 0)
    out = {
        f"{prefix}_EW": np.nan,
        f"{prefix}_DEPTH": np.nan,
        f"{prefix}_ABSFRAC90": np.nan,
        f"{prefix}_MAXWIDTH90_KMS": np.nan,
    }
    if valid.sum() < 20 or valid.sum() / max(sel.sum(), 1) < 0.5:
        return out

    ff = fnorm.copy()
    medfill = np.nanmedian(ff[valid])
    tmp = np.where(np.isfinite(ff), ff, medfill)
    sm = median_filter(tmp, size=5, mode="nearest")
    sm[~valid] = np.nan

    deficit = np.zeros_like(sm)
    deficit[valid] = np.clip(1.0 - sm[valid], 0.0, None)
    # Integrate only inside the requested region.
    gv = grid[sel]
    dv = deficit[sel]
    vv = valid[sel]
    dv = np.where(vv, dv, 0.0)
    ew = float(np.trapz(dv, gv))
    depth = float(np.nanmax(deficit[valid]))
    abs90 = valid & (sm < 0.90)
    absfrac90 = float(abs90.sum() / valid.sum())

    local_abs = abs90[sel]
    segs = [s for s in contiguous_true_segments(local_abs) if (s[1] - s[0]) >= 3]
    if segs:
        maxw_a = max(gv[e - 1] - gv[s] for s, e in segs)
        lam0 = float(np.nanmedian(gv))
        maxw_kms = float(maxw_a / lam0 * C_KMS)
    else:
        maxw_kms = 0.0

    out.update({
        f"{prefix}_EW": ew,
        f"{prefix}_DEPTH": depth,
        f"{prefix}_ABSFRAC90": absfrac90,
        f"{prefix}_MAXWIDTH90_KMS": maxw_kms,
    })
    return out


def relativistic_shift_lambda(lam0: float, v_kms: float) -> float:
    beta = np.clip(v_kms / C_KMS, -0.999, 0.999)
    dop = math.sqrt((1.0 + beta) / (1.0 - beta))
    return lam0 * dop


def matched_filter_score(grid: np.ndarray, fnorm: np.ndarray, ivnorm: np.ndarray,
                         line_list: Sequence[float], cfg: Config) -> Tuple[float, float]:
    valid = np.isfinite(fnorm) & np.isfinite(ivnorm) & (ivnorm > 0)
    if valid.sum() < 20:
        return np.nan, np.nan

    d = np.zeros_like(fnorm)
    d[valid] = np.clip(1.0 - fnorm[valid], 0.0, None)
    w = np.zeros_like(ivnorm)
    cap = np.nanpercentile(ivnorm[valid], 95)
    w[valid] = np.clip(ivnorm[valid], 0, cap)

    best_score = -np.inf
    best_v = np.nan
    velocities = np.arange(cfg.match_vmin, cfg.match_vmax + 0.5 * cfg.match_dv, cfg.match_dv)
    for v in velocities:
        t = np.zeros_like(grid)
        for lam0 in line_list:
            lc = relativistic_shift_lambda(lam0, v)
            sigma_a = lc * cfg.match_sigma_kms / C_KMS
            if sigma_a > 0:
                t += np.exp(-0.5 * ((grid - lc) / sigma_a) ** 2)
        support = t > 1e-4
        use = valid & support
        template_power = float(np.sum(t[support] ** 2))
        covered_power = float(np.sum(t[use] ** 2))
        if (use.sum() < 10 or template_power <= 0
                or covered_power / template_power < cfg.min_template_coverage):
            continue
        num = np.sum(w[use] * d[use] * t[use])
        den = math.sqrt(
            max(np.sum(w[use] * d[use] ** 2), 1e-30)
            * max(np.sum(w[use] * t[use] ** 2), 1e-30)
        )
        score = num / den if den > 0 else np.nan
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best_v = float(v)
    if not np.isfinite(best_score):
        return np.nan, np.nan
    return best_score, best_v


def extract_features_one(row: pd.Series, continuum_model: GlobalPCAModel, cfg: Config) -> Dict[str, float]:
    out: Dict[str, object] = {
        "ROW_INDEX": int(row.name),
        "LABEL": int(row.LABEL),
        "Z_INPUT": float(row.Z),
        "SOURCE_GROUP_ID": int(row.SOURCE_GROUP_ID),
        "SPLIT": str(row.SPLIT),
        "READ_OK": 0,
        "FEATURE_OK": 0,
        "FE_INFO_AVAILABLE": 0,
        "ERROR": "",
        "PCA_SMC_STATUS": "NOT_RUN",
        "N_VALID_INITIAL": 0,
        "REST_SPAN_VALID": np.nan,
        "SMC_EBV_FIT": np.nan,
        "SMC_EBV_EXTENDED": 0,
        "SMC_EBV_AT_PRIMARY_BOUNDARY": 0,
        "SMC_EBV_AT_FINAL_BOUNDARY": 0,
        "SMC_EBV_PRIMARY_BEST": np.nan,
        "SMC_SCORE_PRIMARY_BEST": np.inf,
        "CONTINUUM_FIT_SCORE": np.nan,
        "CONTINUUM_NFIT": 0,
        "GLOBAL_COVERAGE": 0.0,
        "N_AFTER_CLIP_1": -1,
        "N_AFTER_CLIP_2": -1,
        "N_AFTER_CLIP_3": -1,
        "N_AFTER_CLIP_4": -1,
    }

    try:
        spec = read_spectrum(row.PATH, row.SURVEY)
        out["READ_OK"] = 1
        out["RA"] = float(spec.ra) if np.isfinite(spec.ra) else np.nan
        out["DEC"] = float(spec.dec) if np.isfinite(spec.dec) else np.nan
        out["WAVE_MIN_OBS"] = float(np.nanmin(spec.wave)) if len(spec.wave) else np.nan
        out["WAVE_MAX_OBS"] = float(np.nanmax(spec.wave)) if len(spec.wave) else np.nan
        out["IVAR_ASSUMED_UNITY"] = float("missing_ivar_assumed_unity" in spec.quality_note)

        wr, f, iv, m = observed_to_rest(spec, row.Z)
        yg, wg, valid = resample_to_grid(wr, f, iv, m, continuum_model.grid, cfg.max_interp_gap_angstrom)

        # Preserve pre-fit diagnostics even if reconstruction later fails.
        out["GLOBAL_COVERAGE"] = float(valid.mean())
        out["N_VALID_INITIAL"] = int(
            np.sum(valid & np.isfinite(yg) & np.isfinite(wg) & (wg > 0))
        )

        mflux, fnorm, ivnorm, ebv, fit_score, nfit, pdiag = reconstruct_pca_smc(
            yg, wg, valid, continuum_model, cfg
        )

        out["PCA_SMC_STATUS"] = str(pdiag.get("PCA_SMC_STATUS", "UNKNOWN"))
        out["N_VALID_INITIAL"] = int(pdiag.get("N_VALID_INITIAL", out["N_VALID_INITIAL"]))
        out["REST_SPAN_VALID"] = float(pdiag.get("REST_SPAN_VALID", np.nan))
        out["SMC_EBV_FIT"] = float(ebv) if np.isfinite(ebv) else np.nan
        out["SMC_EBV_EXTENDED"] = int(pdiag.get("EBV_EXTENDED", 0))
        out["SMC_EBV_AT_PRIMARY_BOUNDARY"] = int(pdiag.get("EBV_AT_PRIMARY_BOUNDARY", 0))
        out["SMC_EBV_AT_FINAL_BOUNDARY"] = int(pdiag.get("EBV_AT_FINAL_BOUNDARY", 0))
        out["SMC_EBV_PRIMARY_BEST"] = float(pdiag.get("EBV_PRIMARY_BEST", np.nan))
        out["SMC_SCORE_PRIMARY_BEST"] = float(pdiag.get("SCORE_PRIMARY_BEST", np.inf))
        out["CONTINUUM_FIT_SCORE"] = float(fit_score) if np.isfinite(fit_score) else np.nan
        out["CONTINUUM_NFIT"] = int(nfit)
        for k in ("N_AFTER_CLIP_1", "N_AFTER_CLIP_2", "N_AFTER_CLIP_3", "N_AFTER_CLIP_4"):
            out[k] = int(pdiag.get(k, -1))

        if np.isfinite(fnorm).sum() < 20:
            raise RuntimeError(
                "PCA x SMC continuum reconstruction failed: "
                + str(out["PCA_SMC_STATUS"])
            )

        for rname, (lo, hi) in DIAG_REGIONS.items():
            sel = (continuum_model.grid >= lo) & (continuum_model.grid <= hi)
            reg_valid = sel & np.isfinite(fnorm) & np.isfinite(ivnorm) & (ivnorm > 0)
            out[f"AVAILABLE_{rname}"] = int(
                reg_valid.sum() >= 20
                and reg_valid.sum() / max(sel.sum(), 1) >= 0.5
            )
            out[f"COVERAGE_{rname}"] = float(reg_valid.sum() / max(sel.sum(), 1))
            out.update(
                region_features(
                    continuum_model.grid, fnorm, ivnorm, lo, hi, rname
                )
            )

        for tname, lines in MATCH_TEMPLATES.items():
            score_m, shift = matched_filter_score(
                continuum_model.grid, fnorm, ivnorm, lines, cfg
            )
            out[f"MATCH_{tname}_SCORE"] = score_m
            out[f"MATCH_{tname}_SHIFT"] = shift

        if cfg.use_fe_joint_features:
            add_fe_joint_features(out)

        out["FE_INFO_AVAILABLE"] = int(
            out.get("AVAILABLE_FEIII", 0) == 1
            or out.get("AVAILABLE_FEII_UV23", 0) == 1
            or out.get("AVAILABLE_FEII_UV1", 0) == 1
        )
        out["FEATURE_OK"] = 1
        out["ERROR"] = ""

    except Exception as exc:
        out["FEATURE_OK"] = 0
        out["FE_INFO_AVAILABLE"] = 0
        out["ERROR"] = repr(exc)
        for rname in DIAG_REGIONS:
            out.setdefault(f"AVAILABLE_{rname}", 0)
            out.setdefault(f"COVERAGE_{rname}", 0.0)

    return out


def add_fe_joint_features(out: Dict[str, object]) -> None:
    """Only combine measured features; missing wavelengths remain NaN.

    Ratios are dimensionless diagnostics of measured equivalent widths,
    not a physical optical-depth ratio. No S/N, z, survey or coverage is used.
    """
    uv1 = float(out.get("FEII_UV1_EW", np.nan))
    uv23 = float(out.get("FEII_UV23_EW", np.nan))
    fe3 = float(out.get("FEIII_EW", np.nan))
    mg = float(out.get("MGII_EW", np.nan))
    fe2 = np.nansum([uv1, uv23]) if (np.isfinite(uv1) and np.isfinite(uv23)) else np.nan
    out["FEII_JOINT_EW"] = fe2
    out["FEII_TO_MGII_EW_RATIO"] = (fe2 / (mg + 1.0)) if np.isfinite(fe2) and np.isfinite(mg) and mg >= 0 else np.nan
    out["FEII_FEIII_JOINT_EW"] = (fe2 + fe3) if np.isfinite(fe2) and np.isfinite(fe3) else np.nan
    # Conservative joint statistic: requires independent observed Fe II windows.
    s1 = float(out.get("MATCH_FEII_UV1_SCORE", np.nan))
    s2 = float(out.get("MATCH_FEII_UV23_SCORE", np.nan))
    out["FEII_JOINT_MATCH_MIN"] = min(s1, s2) if np.isfinite(s1) and np.isfinite(s2) else np.nan


def build_feature_table(df: pd.DataFrame, continuum_model: GlobalPCAModel, cfg: Config) -> pd.DataFrame:
    rows = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="PCA x SMC + feature extraction"):
        row = row.copy()
        row.name = idx
        rows.append(extract_features_one(row, continuum_model, cfg))
    feat = pd.DataFrame(rows).sort_values("ROW_INDEX").reset_index(drop=True)
    idcols = df[["PATH", "SURVEY", "Z", "LABEL", "SOURCE_GROUP_ID", "SPLIT"]].copy().reset_index(drop=True)
    drop = [c for c in ["LABEL", "SOURCE_GROUP_ID", "SPLIT"] if c in feat.columns]
    return pd.concat([idcols, feat.drop(columns=drop)], axis=1)


# -----------------------------------------------------------------------------
# ML helpers
# -----------------------------------------------------------------------------

# Explicit feature whitelist: SMC_EBV_FIT, continuum-fit score, coverage,
# redshift, survey and all other diagnostics are intentionally absent.
PROFILE_SUFFIXES = ("_EW", "_DEPTH", "_ABSFRAC90", "_MAXWIDTH90_KMS")


def get_feature_columns(feat: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for c in feat.columns:
        if any(c.startswith(r + "_") and c.endswith(PROFILE_SUFFIXES) for r in DIAG_REGIONS):
            cols.append(c)
        elif c.startswith("MATCH_") and (c.endswith("_SCORE") or c.endswith("_SHIFT")):
            cols.append(c)
    for c in ("FEII_JOINT_EW", "FEII_TO_MGII_EW_RATIO",
              "FEII_FEIII_JOINT_EW", "FEII_JOINT_MATCH_MIN"):
        if c in feat.columns:
            cols.append(c)
    # deterministic order
    return sorted(set(cols))


def class_balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    cmap = {int(c): float(w) for c, w in zip(classes, cw)}
    return np.asarray([cmap[int(v)] for v in y], dtype=float)


def make_xgb_common(cfg: Config) -> dict:
    return dict(
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_learning_rate,
        subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample_bytree,
        min_child_weight=cfg.xgb_min_child_weight,
        reg_lambda=cfg.xgb_reg_lambda,
        reg_alpha=cfg.xgb_reg_alpha,
        tree_method="hist",
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
        missing=np.nan,
    )


def binary_metrics_from_probs(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "n_selected": int(pred.sum()),
        "n_true_positive": int(np.sum((y == 1) & (pred == 1))),
        "n_actual_positive": int(np.sum(y == 1)),
        "n_false_positive": int(np.sum((y == 0) & (pred == 1))),
        "n_false_negative": int(np.sum((y == 1) & (pred == 0))),
        "n_true_negative": int(np.sum((y == 0) & (pred == 0))),
    }


def threshold_for_target_recall(y: np.ndarray, p: np.ndarray, target_recall: float) -> float:
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    if len(pos) == 0:
        return 1.0
    k = int(math.ceil(float(target_recall) * len(pos)))
    k = min(max(k, 1), len(pos))
    # Tiny epsilon ensures probability ties at the boundary remain selected.
    return float(max(0.0, pos[k - 1] - 1e-12))


def evaluate_multiclass_probs(y: np.ndarray, p: np.ndarray) -> dict:
    pred = np.argmax(p, axis=1)
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2, 3])),
        "classification_report": classification_report(
            y, pred, labels=[0, 1, 2, 3], output_dict=True, zero_division=0
        ),
    }
    yfe = (y == 3).astype(int)
    if len(np.unique(yfe)) == 2:
        out["felobal_pr_auc_from_multiclass"] = float(average_precision_score(yfe, p[:, 3]))
    return out


def write_source_split_audit(feat: pd.DataFrame, outdir: Path) -> None:
    """Fail loudly if one physical source is present in multiple splits."""
    audit = feat.groupby("SOURCE_GROUP_ID", dropna=False).agg(
        N_SPECTRA=("PATH", "size"),
        N_SPLITS=("SPLIT", "nunique"),
        SPLITS=("SPLIT", lambda x: ",".join(sorted(set(map(str, x))))),
        N_LABELS=("LABEL", "nunique"),
    ).reset_index()
    audit.to_csv(outdir / "source_split_audit.csv", index=False)
    bad = audit[audit["N_SPLITS"] > 1]
    bad.to_csv(outdir / "source_split_leakage_audit.csv", index=False)
    if len(bad):
        raise RuntimeError(f"SOURCE GROUP LEAKAGE: {len(bad)} groups span multiple splits")
    exact = feat.assign(SPECTRUM_NAME=feat.PATH.map(lambda x: Path(str(x)).name))
    leakage = exact.groupby(["SURVEY", "SPECTRUM_NAME"])["SPLIT"].nunique()
    if (leakage > 1).any():
        raise RuntimeError("IDENTICAL SPECTRUM LEAKAGE across train/val/test; "
                           "review exact filenames and source-group assignments")


def write_stratified_diagnostics(usable: pd.DataFrame, p_binary: np.ndarray,
                                 outdir: Path, threshold: float) -> None:
    """Report test-only conditional recall and FPR; no threshold tuning."""
    test = usable[usable["SPLIT"] == "test"].copy()
    # Predictions supplied in usable row order.
    probs = pd.Series(p_binary, index=usable.index)
    test["P_FELOBAL_DIRECT"] = probs.loc[test.index].to_numpy()
    test["FE_TRUE"] = test["LABEL"].eq(3)
    test["FE_PRED"] = test["P_FELOBAL_DIRECT"] >= threshold
    zedges = [0.0, 1.0, 1.5, 2.5, 3.0, 4.0, np.inf]
    test["Z_BIN"] = pd.cut(test["Z"], zedges, include_lowest=True).astype(str)
    records = []
    for axis in ("ALL", "SURVEY", "Z_BIN"):
        groups = [("ALL", test)] if axis == "ALL" else list(test.groupby(axis, dropna=False))
        for name, part in groups:
            tp = int((part.FE_TRUE & part.FE_PRED).sum())
            fn = int((part.FE_TRUE & ~part.FE_PRED).sum())
            fp = int((~part.FE_TRUE & part.FE_PRED).sum())
            tn = int((~part.FE_TRUE & ~part.FE_PRED).sum())
            records.append(dict(AXIS=axis, BIN=str(name), N=len(part), N_FE=tp+fn,
                                TP=tp, FN=fn, FP=fp, TN=tn,
                                RECALL=tp/(tp+fn) if tp+fn else np.nan,
                                FPR=fp/(fp+tn) if fp+tn else np.nan,
                                PRECISION=tp/(tp+fp) if tp+fp else np.nan,
                                THRESHOLD=threshold))
    pd.DataFrame(records).to_csv(outdir / "test_stratified_performance.csv", index=False)


def write_coverage_diagnostics(feat: pd.DataFrame, outdir: Path) -> None:
    q = feat.copy()
    q["EXCLUDED"] = (q["FEATURE_OK"] != 1) | (q["FE_INFO_AVAILABLE"] != 1)
    q["Z_BIN"] = pd.cut(q["Z"], [0, 1, 1.5, 2.5, 3, 4, np.inf],
                         include_lowest=True).astype(str)
    records = []
    for axis in ("LABEL", "SURVEY", "Z_BIN"):
        for name, part in q.groupby(axis, dropna=False):
            records.append(dict(AXIS=axis, BIN=str(name), N=len(part),
                                N_EXCLUDED=int(part.EXCLUDED.sum()),
                                EXCLUSION_RATE=float(part.EXCLUDED.mean())))
    pd.DataFrame(records).to_csv(outdir / "coverage_exclusion_by_group.csv", index=False)
    # Raw observed coverage is QA only; never passed to the classifier.
    cols = ["PATH", "SURVEY", "Z", "LABEL", "SPLIT", "FEATURE_OK",
            "FE_INFO_AVAILABLE", "PCA_SMC_STATUS", "GLOBAL_COVERAGE",
            "N_VALID_INITIAL", "REST_SPAN_VALID"]
    cols += sorted(c for c in q if c.startswith(("AVAILABLE_", "COVERAGE_")))
    q[[c for c in cols if c in q.columns]].to_csv(
        outdir / "wavelength_coverage_diagnostics.csv.gz", index=False, compression="gzip")


def train_models(feat: pd.DataFrame, outdir: Path, cfg: Config) -> dict:
    usable = feat[(feat["FEATURE_OK"] == 1) & (feat["FE_INFO_AVAILABLE"] == 1)].copy()
    feat.loc[(feat["FEATURE_OK"] == 1) & (feat["FE_INFO_AVAILABLE"] != 1),
             ["ERROR"]] = "NO_FE_REGION_COVERAGE"
    if len(usable) == 0:
        raise RuntimeError("No usable spectra with Fe-related wavelength coverage remain.")

    feature_cols = get_feature_columns(usable)
    if not feature_cols:
        raise RuntimeError("No classification features were produced.")
    expected_nfeatures = 44 if cfg.use_fe_joint_features else 40
    if len(feature_cols) != expected_nfeatures:
        raise RuntimeError(
            f"Feature count mismatch: expected {expected_nfeatures}, "
            f"got {len(feature_cols)}. Check Fe joint-feature configuration."
        )
    with open(outdir / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    # Safety check: nuisance continuum parameters MUST NOT enter the classifier.
    forbidden = {
        "SMC_EBV_FIT", "SMC_EBV_EXTENDED", "SMC_EBV_AT_PRIMARY_BOUNDARY",
        "SMC_EBV_AT_FINAL_BOUNDARY", "SMC_EBV_PRIMARY_BEST",
        "SMC_SCORE_PRIMARY_BEST", "CONTINUUM_FIT_SCORE", "CONTINUUM_NFIT",
        "GLOBAL_COVERAGE", "N_VALID_INITIAL", "REST_SPAN_VALID",
        "N_AFTER_CLIP_1", "N_AFTER_CLIP_2", "N_AFTER_CLIP_3", "N_AFTER_CLIP_4",
        "Z", "Z_INPUT"
    }
    leak = forbidden.intersection(feature_cols)
    if leak:
        raise RuntimeError(f"Forbidden continuum/redshift diagnostics leaked into ML features: {sorted(leak)}")

    train = usable[usable["SPLIT"] == "train"].copy()
    val = usable[usable["SPLIT"] == "val"].copy()
    test = usable[usable["SPLIT"] == "test"].copy()
    if min(len(train), len(val), len(test)) == 0:
        raise RuntimeError("Train/validation/test became empty after feature-quality filtering.")

    Xtr, Xva, Xte = train[feature_cols], val[feature_cols], test[feature_cols]
    ytr = train["LABEL"].values.astype(int)
    yva = val["LABEL"].values.astype(int)
    yte = test["LABEL"].values.astype(int)
    common = make_xgb_common(cfg)
    metrics: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # PRIMARY MODEL: FeLoBAL vs everything else.
    # ------------------------------------------------------------------
    ytr_fe = (ytr == 3).astype(int)
    yva_fe = (yva == 3).astype(int)
    yte_fe = (yte == 3).astype(int)

    binary = XGBClassifier(**common, objective="binary:logistic", eval_metric="logloss",
                           early_stopping_rounds=cfg.xgb_early_stopping_rounds)
    w = class_balanced_sample_weights(ytr_fe)
    w *= np.where(ytr == 2, cfg.lobal_hard_negative_factor, 1.0)
    binary.fit(Xtr, ytr_fe, sample_weight=w, eval_set=[(Xva, yva_fe)], verbose=False)
    binary.save_model(outdir / "felobal_binary_xgb.json")

    pva_fe = binary.predict_proba(Xva)[:, 1]
    pte_fe = binary.predict_proba(Xte)[:, 1]
    metrics["felobal_pr_auc_val"] = float(average_precision_score(yva_fe, pva_fe))
    metrics["felobal_pr_auc_test"] = float(average_precision_score(yte_fe, pte_fe))
    metrics["felobal_val_at_0p5"] = binary_metrics_from_probs(yva_fe, pva_fe, 0.5)
    metrics["felobal_test_at_0p5"] = binary_metrics_from_probs(yte_fe, pte_fe, 0.5)

    thresholds = {}
    for target in cfg.recall_targets:
        t = threshold_for_target_recall(yva_fe, pva_fe, target)
        key = f"recall_{int(round(target*100)):02d}"
        thresholds[key] = {
            "target_recall": float(target),
            "threshold_from_validation": float(t),
            "validation": binary_metrics_from_probs(yva_fe, pva_fe, t),
            "test": binary_metrics_from_probs(yte_fe, pte_fe, t),
        }
    with open(outdir / "felobal_recall_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    metrics["felobal_recall_thresholds"] = thresholds

    # ------------------------------------------------------------------
    # AUXILIARY MODEL: four classes, useful for diagnostic interpretation.
    # ------------------------------------------------------------------
    multiclass = XGBClassifier(
        **common, objective="multi:softprob", num_class=4, eval_metric="mlogloss",
        early_stopping_rounds=cfg.xgb_early_stopping_rounds
    )
    wm = class_balanced_sample_weights(ytr)
    multiclass.fit(Xtr, ytr, sample_weight=wm, eval_set=[(Xva, yva)], verbose=False)
    multiclass.save_model(outdir / "multiclass_xgb.json")
    pva_multi = multiclass.predict_proba(Xva)
    pte_multi = multiclass.predict_proba(Xte)
    metrics["multiclass_val"] = evaluate_multiclass_probs(yva, pva_multi)
    metrics["multiclass_test"] = evaluate_multiclass_probs(yte, pte_multi)

    predte = np.argmax(pte_multi, axis=1)
    cm = confusion_matrix(yte, predte, labels=[0, 1, 2, 3])
    pd.DataFrame(cm, index=["true0", "true1", "true2", "true3"],
                 columns=["pred0", "pred1", "pred2", "pred3"]).to_csv(
                     outdir / "confusion_multiclass.csv"
                 )

    # Compact prediction table. E(B-V) remains only in features_all.csv.gz
    # as a continuum-fit diagnostic; it is not used in either classifier.
    pred = usable[["PATH", "SURVEY", "Z", "LABEL", "SOURCE_GROUP_ID", "SPLIT"]].copy()
    pdir = binary.predict_proba(usable[feature_cols])[:, 1]
    write_stratified_diagnostics(usable, pdir, outdir,
                                 thresholds["recall_97"]["threshold_from_validation"])
    pmul = multiclass.predict_proba(usable[feature_cols])
    pred["P_FELOBAL_DIRECT"] = pdir
    pred["P_NONBAL"] = pmul[:, 0]
    pred["P_HIBAL"] = pmul[:, 1]
    pred["P_LOBAL"] = pmul[:, 2]
    pred["P_FELOBAL_MULTI"] = pmul[:, 3]
    pred["CLASS_PRED_MULTI"] = np.argmax(pmul, axis=1)
    pred.to_csv(outdir / "training_predictions.csv.gz", index=False, compression="gzip")
    metrics["manual_review_candidates"] = write_model_error_lists(
        pred, outdir, thresholds["recall_97"]["threshold_from_validation"]
    )

    metrics["n_usable"] = int(len(usable))
    metrics["n_train"] = int(len(train))
    metrics["n_val"] = int(len(val))
    metrics["n_test"] = int(len(test))
    metrics["feature_count"] = int(len(feature_cols))
    metrics["feature_columns"] = feature_cols
    metrics["class_counts_usable"] = {
        str(int(k)): int(v) for k, v in usable["LABEL"].value_counts().sort_index().items()
    }
    metrics["important_note"] = (
        "SMC_EBV_FIT is a continuum-reconstruction nuisance parameter only and is not a model feature."
    )
    return metrics


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FeLoBAL PCA x SMC + XGBoost (default 40 features, corrected labels)."
    )
    parser.add_argument(
        "train_txt", nargs="?", default="FeLoBAL_fourclass_training.txt",
        help="Training input: PATH SURVEY Z LABEL: ",
    )
    parser.add_argument("--outdir", default="felobal_model", help="New output directory")
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument("--enable-fe-joint-features", action="store_true",
                               help="EXPERIMENTAL 44-feature variant (not the default)")
    feature_group.add_argument("--disable-fe-joint-features", action="store_true",
                               help="40-feature default; retained for command compatibility")
    parser.add_argument("--conflict-policy", choices=["exclude", "error", "keep"],
                        default="exclude", help="Action on one exact spectrum with inconsistent labels")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Audit TXT labels, conflicts and class counts, without FITS reading/training")
    parser.add_argument("--n-jobs", type=int, default=None, help="XGBoost CPU threads")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for splits, PCA, and XGBoost (omit to use the Config default)",
    )
    parser.add_argument("--max-interp-gap", type=float, default=None)
    parser.add_argument("--min-template-coverage", type=float, default=None)
    parser.add_argument("--grid-step", type=float, default=None)
    parser.add_argument("--min-pca-coverage", type=float, default=None)
    parser.add_argument("--pca-components", type=int, default=None)
    parser.add_argument("--smc-ebv-max", type=float, default=None)
    parser.add_argument("--smc-ebv-step", type=float, default=None)
    parser.add_argument("--smc-ebv-extended-max", type=float, default=None)
    args = parser.parse_args()

    cfg = Config() if args.seed is None else Config(random_state=args.seed)
    cfg.use_fe_joint_features = bool(args.enable_fe_joint_features)
    for arg, name in [
        ("n_jobs", "n_jobs"), ("max_interp_gap", "max_interp_gap_angstrom"),
        ("min_template_coverage", "min_template_coverage"),
        ("grid_step", "grid_step"),
        ("min_pca_coverage", "min_pca_training_coverage"),
        ("pca_components", "pca_components"),
        ("smc_ebv_max", "smc_ebv_max"),
        ("smc_ebv_step", "smc_ebv_step"),
        ("smc_ebv_extended_max", "smc_ebv_extended_max"),
    ]:
        value = getattr(args, arg)
        if value is not None:
            setattr(cfg, name, value)
    if cfg.max_interp_gap_angstrom <= 0 or not 0 < cfg.min_template_coverage <= 1:
        raise ValueError("Invalid interpolation gap or template coverage")
    if cfg.smc_ebv_extended_max < cfg.smc_ebv_max or cfg.smc_ebv_step <= 0:
        raise ValueError("Invalid SMC E(B-V) parameters")

    outfile = Path(args.outdir)
    outfile.mkdir(parents=True, exist_ok=True)
    training_file = Path(args.train_txt)
    if not training_file.exists():
        parser.error(f"Training TXT not found: {training_file}")
    text_digest = hashlib.sha256(training_file.read_bytes()).hexdigest()
    with (outfile / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    print(f"Random seed: {cfg.random_state}", flush=True)

    print("[1/6] Loading training table and auditing manual labels")
    df_raw = load_training_table(str(training_file), check_paths=False)
    df, label_stats = audit_exact_spectrum_labels(df_raw, outfile, args.conflict_policy)
    print("Input class counts:", label_stats["input_class_counts"])
    print("Effective class counts:", label_stats["effective_class_counts"])
    manifest = {
        "pipeline": "FeLoBAL scientific pipeline + corrected labels / QA",
        "input_txt": str(training_file.resolve()),
        "input_sha256": text_digest,
        "feature_variant": "full_44" if cfg.use_fe_joint_features else "baseline_40",
        "source_split_policy": {
            "grouping": "SOURCE_GROUP_ID",
            "force_train_if_source_spectra_gt": 10,
            "all_spectra_of_forced_source_stay_together": True,
        },
        "note": ("Labels updated after visual inspection of earlier models; "
                 "new scores are not a strictly blind, independent benchmark. "
                 "Do not compare scores directly across different labels/splits."),
        **label_stats,
    }
    with (outfile / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    if args.preflight_only:
        print("PRE-FLIGHT ONLY: audited labels without touching FITS files.")
        print(f"Audit output: {outfile.resolve()}")
        return
    if fits is None:
        raise ImportError("astropy is required for full training: pip install astropy")

    # Path checking happens AFTER conflicting exact spectra have been excluded.
    missing = sorted({p for p in df.PATH if not os.path.isfile(p)})
    if missing:
        (outfile / "missing_fits_paths.txt").write_text(
            "\n".join(missing) + "\n", encoding="utf-8")
        raise FileNotFoundError(
            f"{len(missing)} required FITS files do not exist. "
            f"See {outfile / 'missing_fits_paths.txt'}; first: {missing[0]}"
        )
    print(f"Training input: {len(df)} spectra across SDSS/BOSS/DESI")
    print(pd.crosstab(df["SURVEY"], df["LABEL"], margins=True))
    print("CAUTION: previous manual checks included old test set. "
          "This evaluation is an internal test, NOT a newly blind external validation.")

    print("\n[2/6] Grouping physical sources (same-file overlaps always unified)")
    df = attach_source_groups(df, cfg.source_match_arcsec)
    n_unknown = int((df["COORDINATES_AVAILABLE"] == 0).sum())
    print(f"Spectra lacking reliable FITS RA/Dec metadata: {n_unknown}")
    df.loc[df["COORDINATES_AVAILABLE"] == 0, ["PATH", "SURVEY", "Z"]].to_csv(
        outfile / "source_group_missing_coordinates.csv", index=False)

    print("\n[3/6] Source-grouped train/validation/test split")
    df = group_stratified_split(df, cfg)
    df.to_csv(outfile / "split_assignments.csv", index=False)
    write_source_split_audit(df, outfile)
    print(pd.crosstab(df["SPLIT"], df["LABEL"], margins=True))

    print("\n[4/6] Training intrinsic-QSO PCA on training nonBAL spectra ONLY")
    continuum_model = fit_continuum_pca_model(df, cfg)
    joblib.dump(continuum_model, outfile / "continuum_pca.joblib")

    print("\n[5/6] PCA x SMC reconstruction and absorption feature extraction")
    feat = build_feature_table(df, continuum_model, cfg)
    feat.to_csv(outfile / "features_all.csv.gz", index=False, compression="gzip")
    write_coverage_diagnostics(feat, outfile)
    failed = feat["FEATURE_OK"] != 1
    excluded = failed | (feat["FE_INFO_AVAILABLE"] != 1)
    feat.loc[excluded, ["PATH", "SURVEY", "Z", "LABEL", "SPLIT", "FEATURE_OK",
                        "FE_INFO_AVAILABLE", "PCA_SMC_STATUS", "ERROR"]].to_csv(
        outfile / "excluded_spectra.csv", index=False)
    print(f"Feature failures: {int(failed.sum())}; "
          f"additional missing Fe coverage: {int((~failed & (feat.FE_INFO_AVAILABLE != 1)).sum())}")
    if failed.any():
        print(feat.loc[failed, "PCA_SMC_STATUS"].value_counts(dropna=False).to_string())
    if "SMC_EBV_EXTENDED" in feat:
        print(f"Adaptive SMC extensions: {int((feat.SMC_EBV_EXTENDED == 1).sum())}")

    print("\n[6/6] Training binary FeLoBAL searcher and auxiliary four-class model")
    metrics = train_models(feat, outfile, cfg)
    metrics["training_input"] = label_stats
    metrics["evaluation_caveat"] = manifest["note"]
    with (outfile / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nTraining complete.")
    print(f"Output directory: {outfile.resolve()}")
    print(f"Feature dimension: {metrics['feature_count']} "
          f"(expected: {44 if cfg.use_fe_joint_features else 40})")
    print("Primary search probability: P_FELOBAL_DIRECT")
    print("Candidate threshold: felobal_recall_thresholds.json (validation-derived)")
    print("Manual-review input: label_mismatches.txt")
    print("The main model does NOT use redshift, survey, E(B-V) or PCA fit QA flags.")
    for name in [
        "run_manifest.json", "label_distribution_audit.csv", "exact_spectrum_label_conflicts.csv",
        "source_group_missing_coordinates.csv", "continuum_pca.joblib",
        "feature_columns.json", "felobal_binary_xgb.json", "multiclass_xgb.json",
        "felobal_recall_thresholds.json", "metrics.json", "training_predictions.csv.gz",
        "label_mismatches.txt", "label_mismatches_audit.csv",
        "felobal_binary_test_errors_at_recall97.csv", "excluded_spectra.csv",
        "source_split_audit.csv", "source_split_leakage_audit.csv",
        "test_stratified_performance.csv", "wavelength_coverage_diagnostics.csv.gz",
    ]:
        if (outfile / name).exists():
            print("  ", outfile / name)


if __name__ == "__main__":
    main()
