#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a DR16Q list of primary and repeat spectra for FeLoX inference.

Select quasars by their DR16Q catalog Z (0.4 <= Z <= 3.4 by default),
then include the primary spectrum and the observations recorded in the
PLATE_DUPLICATE, MJD_DUPLICATE, and FIBERID_DUPLICATE arrays.

Each spectrum has its own PLATE, MJD, FIBERID, and SURVEY. All spectra of
a quasar use the same catalog Z, RA, DEC, SDSS_NAME, and THING_ID.
OBS_TYPE identifies primary and repeat spectra. The inference CSV retains
PATH, SURVEY, and Z. Catalogued spectra missing locally go to a separate CSV.

Examples
--------
    python build_all_QSO_spectra_DR16Q.py --sample-size 0

    python build_all_QSO_spectra_DR16Q.py \
        --zmin 3.4 --zmax 4.3 \
        --output DR16Q_all_z3p4_4p3.csv \
        --missing-output missing_QSO_spectra_DR16Q_z3p4_4p3.csv

    python build_all_QSO_spectra_DR16Q.py --sample-size 1000

Requires: astropy, numpy.  Does not download spectra.
"""

import argparse
import csv
from collections import Counter
from itertools import chain, repeat
from pathlib import Path

import numpy as np
from astropy.io import fits


DEFAULT_CATALOG = "/data/public_data/SDSS_DR16/catalog/DR16Q_v4.fits"
DEFAULT_ROOT = "/data/public_data/SDSS_DR16/spectro"
DUPLICATE_COLUMNS = ("PLATE_DUPLICATE", "MJD_DUPLICATE", "FIBERID_DUPLICATE")
SURVEY_BY_SPECTRO = {1: "SDSS", 2: "BOSS"}

OUTPUT_COLUMNS = [
    "PATH", "SURVEY", "Z",
    "RA", "DEC",
    "PLATE", "MJD", "FIBERID",
    "SDSS_NAME", "THING_ID", "OBS_TYPE",
]

MISSING_COLUMNS = ["EXPECTED_PATH", *OUTPUT_COLUMNS[1:]]


def spectrum_path(root, plate, mjd, fiber, layout):
    """Find a local spectrum. Return None if no file exists."""
    fname = f"spec-{plate:04d}-{mjd:05d}-{fiber:04d}.fits"
    subdir = f"{plate:04d}"
    prefixes = (
        [root]
        if layout == "flat"
        else [root / subdir]
        if layout == "plate"
        else [root, root / subdir]
    )
    for directory in prefixes:
        for extension in ("", ".gz"):
            candidate = directory / (fname + extension)
            if candidate.is_file():
                return str(candidate)
    return None


def _decode_string(value):
    """Convert FITS byte/string values to a clean Python string."""
    if value is None:
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _optional_array(table, cols, name, dtype=None):
    """Return a catalog column if present, otherwise None."""
    if name not in cols:
        return None
    arr = np.asarray(table[name])
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _finite_or_blank(value, precision=8):
    """Format a finite float; otherwise return an empty CSV field."""
    try:
        value = float(value)
    except Exception:
        return ""
    if not np.isfinite(value):
        return ""
    return f"{value:.{precision}f}"


def _int_or_blank(value):
    """Format an integer-like catalog value; otherwise return blank."""
    try:
        value = int(value)
    except Exception:
        return ""
    return str(value)


def repeat_observations(table, cols, selected):
    """Return aligned repeat spectra for the selected catalog rows."""
    names = list(DUPLICATE_COLUMNS)
    if "SPECTRO_DUPLICATE" in cols:
        names.append("SPECTRO_DUPLICATE")
    columns = [np.asarray(table[name]) for name in names]
    columns = [column[:, None] if column.ndim == 1 else column for column in columns]
    plates, mjds, fibers = columns[:3]
    if plates.ndim != 2 or any(column.shape != plates.shape for column in columns):
        raise ValueError("DR16Q duplicate columns must have the same row and slot dimensions")

    # Inspect every slot. Empty slots do not have a positive identifier triplet.
    valid = plates > 0
    valid &= mjds > 0
    valid &= fibers > 0
    valid &= selected[:, None]
    rows, slots = np.nonzero(valid)
    identifiers = zip(plates[rows, slots], mjds[rows, slots], fibers[rows, slots])
    instrument = columns[3][rows, slots] if len(columns) == 4 else repeat(0)
    return zip(rows, identifiers, repeat("repeat"), instrument)


def main():
    p = argparse.ArgumentParser(
        description="DR16Q_v4 -> FeLoX inference CSV of primary and repeat spectra"
    )
    p.add_argument("--catalog", default=DEFAULT_CATALOG)
    p.add_argument("--spectra-root", default=DEFAULT_ROOT)
    p.add_argument("--output")
    p.add_argument("--missing-output")
    p.add_argument("--sample-output")
    p.add_argument("--sample-size", type=int, default=1000, help="Set to 0 to skip the sample CSV")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--zmin", type=float, default=0.4)
    p.add_argument("--zmax", type=float, default=3.4)
    p.add_argument("--layout", choices=("flat", "plate", "auto"), default="auto")
    p.add_argument(
        "--require-zwarning-zero",
        action="store_true",
        help="Keep only QSO catalog rows with primary ZWARNING = 0, for both observation types",
    )
    args = p.parse_args()

    if not 0 <= args.zmin < args.zmax:
        p.error("Require 0 <= zmin < zmax")
    if args.sample_size < 0:
        p.error("--sample-size must be >= 0")

    ztag = f"z{args.zmin:g}_{args.zmax:g}".replace(".", "p")
    suffix = f"DR16Q_{ztag}_primary_repeat.csv"
    args.output = args.output or f"all_QSO_spectra_{suffix}"
    args.missing_output = args.missing_output or f"missing_QSO_spectra_{suffix}"
    args.sample_output = args.sample_output or f"QSO_test_{args.sample_size}_{suffix}"

    catalog = Path(args.catalog)
    root = Path(args.spectra_root)
    if not catalog.is_file():
        p.error(f"Catalog not found: {catalog}")
    if not root.is_dir():
        p.error(f"Spectrum directory not found: {root}")

    rng = np.random.default_rng(args.seed)
    reservoir = []
    survey_counts = Counter()
    missing_by_survey = Counter()
    found_by_type = Counter()
    missing_by_type = Counter()
    zbin_counts = Counter()
    n_valid = n_found = n_missing = n_duplicate = 0
    n_bad_coord = 0
    seen = set()

    with fits.open(catalog, memmap=True) as hdul:
        table = next(
            (
                h.data
                for h in hdul[1:]
                if isinstance(h, (fits.BinTableHDU, fits.TableHDU))
                and h.data is not None
            ),
            None,
        )
        if table is None:
            raise RuntimeError("No binary table in the catalog")

        cols = set(table.names)
        required = {"PLATE", "MJD", "FIBERID", "Z", "RA", "DEC", *DUPLICATE_COLUMNS}
        missing_cols = required - cols
        if missing_cols:
            raise KeyError(
                "DR16Q catalog is missing required columns "
                f"{sorted(missing_cols)}. Available columns include: "
                f"{sorted(cols)[:80]}"
            )
        if args.require_zwarning_zero and "ZWARNING" not in cols:
            raise KeyError("--require-zwarning-zero requested but ZWARNING not present")

        # Access only columns required for this operation rather than
        # materializing the full DR16Q FITS table.
        z = np.asarray(table["Z"], dtype=np.float64)
        ra = np.asarray(table["RA"], dtype=np.float64)
        dec = np.asarray(table["DEC"], dtype=np.float64)
        plate = np.asarray(table["PLATE"], dtype=np.int64)
        mjd = np.asarray(table["MJD"], dtype=np.int64)
        fiber = np.asarray(table["FIBERID"], dtype=np.int64)

        sdss_name = _optional_array(table, cols, "SDSS_NAME")
        thing_id = _optional_array(table, cols, "THING_ID")

        good = np.isfinite(z) & (z >= args.zmin) & (z <= args.zmax)
        if args.require_zwarning_zero:
            good &= np.asarray(table["ZWARNING"]) == 0

        primary_indices = np.flatnonzero(good & (plate > 0) & (mjd > 0) & (fiber > 0))
        primary = (
            (idx, (plate[idx], mjd[idx], fiber[idx]), "primary", 0)
            for idx in primary_indices
        )
        repeats = repeat_observations(table, cols, good)

        print(f"Catalog rows:                 {len(table):,}")
        print(f"Selected QSO catalog rows:    {np.count_nonzero(good):,}")
        print(f"Valid primary identifiers:   {len(primary_indices):,}")
        print(f"Requested z range:            [{args.zmin}, {args.zmax}]")
        print(f"Local spectrum directory:     {root}")
        print("Coordinates:                  DR16Q catalog RA/DEC")
        print(f"Optional SDSS_NAME present:   {'yes' if sdss_name is not None else 'no'}")
        print(f"Optional THING_ID present:    {'yes' if thing_id is not None else 'no'}")

        with open(args.output, "w", newline="", encoding="utf-8") as fout, \
             open(args.missing_output, "w", newline="", encoding="utf-8") as fmiss:

            writer = csv.DictWriter(fout, fieldnames=OUTPUT_COLUMNS)
            missing_writer = csv.DictWriter(fmiss, fieldnames=MISSING_COLUMNS)
            writer.writeheader()
            missing_writer.writeheader()

            # Visit primaries first so a repeated identifier keeps its primary record.
            for idx, identifiers, obs_type, instrument in chain(primary, repeats):
                pl, mj, fi = map(int, identifiers)

                # Exact spectrum-level deduplication.
                key = (pl, mj, fi)
                if key in seen:
                    n_duplicate += 1
                    continue
                seen.add(key)
                n_valid += 1

                survey = SURVEY_BY_SPECTRO.get(instrument, "SDSS" if pl < 3510 else "BOSS")
                redshift = float(z[idx])
                ra_i = float(ra[idx])
                dec_i = float(dec[idx])

                if not (
                    np.isfinite(ra_i)
                    and np.isfinite(dec_i)
                    and 0.0 <= (ra_i % 360.0) < 360.0
                    and -90.0 <= dec_i <= 90.0
                ):
                    n_bad_coord += 1

                name_i = (
                    _decode_string(sdss_name[idx])
                    if sdss_name is not None
                    else ""
                )
                thing_i = (
                    _int_or_blank(thing_id[idx])
                    if thing_id is not None
                    else ""
                )

                base = {
                    "SURVEY": survey,
                    "Z": f"{redshift:.8f}",
                    "RA": _finite_or_blank(ra_i, 8),
                    "DEC": _finite_or_blank(dec_i, 8),
                    "PLATE": pl,
                    "MJD": mj,
                    "FIBERID": fi,
                    "SDSS_NAME": name_i,
                    "THING_ID": thing_i,
                    "OBS_TYPE": obs_type,
                }

                path = spectrum_path(root, pl, mj, fi, args.layout)

                if path is None:
                    directory = root / f"{pl:04d}" if args.layout == "plate" else root
                    expected = directory / f"spec-{pl:04d}-{mj:05d}-{fi:04d}.fits"
                    missing_writer.writerow(
                        {"EXPECTED_PATH": str(expected), **base}
                    )
                    n_missing += 1
                    missing_by_survey[survey] += 1
                    missing_by_type[obs_type] += 1
                    continue

                row = {"PATH": path, **base}
                writer.writerow(row)
                n_found += 1
                survey_counts[survey] += 1
                found_by_type[obs_type] += 1

                # Diagnostic redshift bins only; these do not affect selection.
                if redshift < 0.6:
                    zbin_counts[f"{args.zmin:g}-0.6"] += 1
                elif redshift <= 2.5:
                    zbin_counts["0.6-2.5"] += 1
                else:
                    zbin_counts[f"2.5-{args.zmax:g}"] += 1

                # Reproducible reservoir sample across successfully located spectra.
                if args.sample_size:
                    if len(reservoir) < args.sample_size:
                        reservoir.append(row.copy())
                    else:
                        j = int(rng.integers(0, n_found))
                        if j < args.sample_size:
                            reservoir[j] = row.copy()

                if n_valid % 100000 == 0:
                    print(
                        f"Processed {n_valid:,}: "
                        f"found {n_found:,}; missing {n_missing:,}",
                        flush=True,
                    )

    if args.sample_size:
        with open(args.sample_output, "w", newline="", encoding="utf-8") as sf:
            sw = csv.DictWriter(sf, fieldnames=OUTPUT_COLUMNS)
            sw.writeheader()
            sw.writerows(reservoir)

    print("\nSummary")
    print(
        f"Unique spectra selected: {n_valid:,} "
        f"(duplicate catalog spectrum entries: {n_duplicate:,})"
    )
    print(f"Local files found:       {n_found:,}")
    print(f"Local files not found:   {n_missing:,}")
    for obs_type in ("primary", "repeat"):
        print(
            f"{obs_type.capitalize():<8} spectra:        "
            f"{found_by_type[obs_type]:,} found, {missing_by_type[obs_type]:,} missing"
        )
    print(f"Rows with bad RA/DEC:    {n_bad_coord:,}")
    print(f"By survey:               {dict(survey_counts)}")
    print(f"By z range (found):      {dict(zbin_counts)}")
    print(f"Missing by survey:       {dict(missing_by_survey)}")
    print(f"Prediction input:        {args.output}")
    print(f"Missing-file audit:      {args.missing_output}")
    if args.sample_size:
        print(
            f"Random sample:           {args.sample_output} "
            f"({len(reservoir):,} spectra)"
        )

    if not n_found:
        raise RuntimeError(
            "No local spectrum found. Check --spectra-root and --layout."
        )


if __name__ == "__main__":
    main()
