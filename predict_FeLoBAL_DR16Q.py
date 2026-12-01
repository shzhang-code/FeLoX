#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score DR16Q spectra with the frozen FeLoBAL models.

Input: a CSV with PATH, SURVEY and Z columns.
Output: DR16Q_all_predictions.csv.gz, with one row per input spectrum.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_COLUMNS = ["PATH", "SURVEY", "Z"]
MODEL_FILES = (
    "config.json", "continuum_pca.joblib", "feature_columns.json",
    "felobal_binary_xgb.json", "multiclass_xgb.json",
)
OUTPUT_NAME = "DR16Q_all_predictions.csv.gz"
QA_COLUMNS = [
    "READ_OK", "FEATURE_OK", "FE_INFO_AVAILABLE", "PCA_SMC_STATUS", "ERROR",
    "RA", "DEC", "GLOBAL_COVERAGE", "REST_SPAN_VALID", "N_VALID_INITIAL",
    "SMC_EBV_FIT", "SMC_EBV_EXTENDED", "SMC_EBV_AT_FINAL_BOUNDARY",
    "CONTINUUM_FIT_SCORE", "CONTINUUM_NFIT",
    "COVERAGE_FEIII", "COVERAGE_FEII_UV23", "COVERAGE_FEII_UV1",
    "COVERAGE_MGII",
]
PROB_COLUMNS = [
    "P_FELOBAL_DIRECT", "P_NONBAL", "P_HIBAL", "P_LOBAL",
    "P_FELOBAL_MULTI", "CLASS_PRED_MULTI",
]
OUTPUT_COLUMNS = [
    "INPUT_ROW", *INPUT_COLUMNS, "PREDICTION_STATUS", *QA_COLUMNS, *PROB_COLUMNS,
]


def import_training_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Training source missing: {path}. Copy the SAME training script "
           "used for the model to train_felobal.py."
        )
    name = "_felobal_training_for_inference"
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import training script: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    if mod.fits is None:
        raise ImportError("Astropy is required to read the input spectral FITS files.")
    # joblib pickles trained with `python train_felobal.py` can reference
    # __main__.GlobalPCAModel rather than an importable module.
    import __main__
    setattr(__main__, "GlobalPCAModel", mod.GlobalPCAModel)
    return mod

def load_models(model_dir: Path, mod):
    import joblib
    from xgboost import XGBClassifier

    with (model_dir / "config.json").open(encoding="utf-8") as f:
        params = json.load(f)
    supported = {f.name for f in fields(mod.Config)}
    unexpected = set(params) - supported
    if unexpected:
        raise RuntimeError(f"Config keys not recognized by training source: {sorted(unexpected)}")
    cfg = mod.Config(**params)
    continuum = joblib.load(model_dir / "continuum_pca.joblib")
    with (model_dir / "feature_columns.json").open(encoding="utf-8") as f:
        feature_cols = json.load(f)
    binary = XGBClassifier()
    multi = XGBClassifier()
    binary.load_model(str(model_dir / "felobal_binary_xgb.json"))
    multi.load_model(str(model_dir / "multiclass_xgb.json"))
    if len(feature_cols) != int(binary.n_features_in_) or len(feature_cols) != int(multi.n_features_in_):
        raise RuntimeError("XGBoost model and feature_columns.json have different feature counts.")
    # XGBoost can check feature names. Make sure the exact training names are retained.
    for name, model in [("binary", binary), ("multiclass", multi)]:
        model_names = model.get_booster().feature_names
        if model_names is not None and list(model_names) != list(feature_cols):
            raise RuntimeError(f"{name}: feature order differs from saved XGBoost model.")
    return cfg, continuum, feature_cols, binary, multi


def validate_input(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f), None)
    if header is None or not set(INPUT_COLUMNS).issubset(header):
        raise ValueError("Input CSV must have header PATH,SURVEY,Z.")


def read_chunks(path, chunk_size):
    offset = 0
    for chunk in pd.read_csv(path, usecols=INPUT_COLUMNS, dtype={"PATH": str, "SURVEY": str},
                             encoding="utf-8-sig", chunksize=chunk_size):
        chunk = chunk.reset_index(drop=True)
        yield offset, chunk
        offset += len(chunk)


def make_batch_prediction(inp, start, mod, cfg, continuum,
                          feature_cols, binary, multi):
    d = inp[INPUT_COLUMNS].copy().reset_index(drop=True)
    d["PATH"] = d["PATH"].fillna("").astype(str).str.strip()
    d["SURVEY"] = d["SURVEY"].fillna("").astype(str).str.upper().str.strip()
    d["Z"] = pd.to_numeric(d["Z"], errors="coerce")
    d["LABEL"] = -1  # placeholder: NOT a training label
    d["SOURCE_GROUP_ID"] = -1
    d["SPLIT"] = "inference"
    valid_input = (
        (d["PATH"] != "") & d["SURVEY"].isin(("SDSS", "BOSS", "DESI")) &
        np.isfinite(d["Z"]) & (d["Z"] > 0)
    )
    # Invalid metadata should not trigger file reading.
    allrows = []
    for i in range(len(d)):
        if valid_input.iloc[i]:
            row = d.iloc[i].copy()
            row.name = i
            result = mod.extract_features_one(row, continuum, cfg)
        else:
            result = {
                "ROW_INDEX": i, "READ_OK": 0, "FEATURE_OK": 0,
                "FE_INFO_AVAILABLE": 0, "PCA_SMC_STATUS": "INVALID_INPUT",
                "ERROR": "Invalid PATH, SURVEY, or Z",
            }
        allrows.append(result)
    feat = pd.DataFrame(allrows)
    for col in feature_cols:
        if col not in feat:
            if (feat["FEATURE_OK"] == 1).any():
                raise RuntimeError(
                    f"Training feature {col} was not generated; check training source and config."
                )
            feat[col] = np.nan
    out = d[INPUT_COLUMNS].copy()
    out.insert(0, "INPUT_ROW", np.arange(start, start + len(d)))
    good = ((feat["FEATURE_OK"] == 1) & (feat["FE_INFO_AVAILABLE"] == 1))
    out["PREDICTION_STATUS"] = np.where(good, "OK",
        np.where(feat["FEATURE_OK"] != 1, "FEATURE_FAILURE", "NO_FE_COVERAGE"))
    for col in QA_COLUMNS:
        out[col] = feat[col].to_numpy() if col in feat else np.nan
    for col in PROB_COLUMNS:
        out[col] = np.nan
    if good.any():
        x = feat.loc[good, feature_cols].copy()
        p = binary.predict_proba(x)[:, 1]
        pm = multi.predict_proba(x)
        ind = np.flatnonzero(good.to_numpy())
        out.loc[ind, "P_FELOBAL_DIRECT"] = p
        for j, col in enumerate(["P_NONBAL", "P_HIBAL", "P_LOBAL", "P_FELOBAL_MULTI"]):
            out.loc[ind, col] = pm[:, j]
        out.loc[ind, "CLASS_PRED_MULTI"] = np.argmax(pm, axis=1)
    return out[OUTPUT_COLUMNS]


@contextmanager
def atomic_output(path):
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as folder:
        temp = Path(folder) / path.name
        yield temp
        temp.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_run_manifest(manifest, chunk_dir, identity, merge_only):
    if not manifest.exists():
        if merge_only or any(chunk_dir.glob("chunk_*.csv.gz")):
            raise RuntimeError("No matching inference manifest. Use a new --outdir for prediction.")
        try:
            with manifest.open("x", encoding="utf-8") as f:
                json.dump(identity, f, indent=2)
        except FileExistsError:
            # Another process initialized the directory. Check its identity below.
            pass
    if json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise RuntimeError("Input, model files, or options differ. Use a new --outdir.")


def merge_chunks(paths, output, expected_rows):
    row_count = 0
    n_scored = 0
    with atomic_output(output) as temp:
        with gzip.open(temp, "wt", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for path in paths:
                with gzip.open(path, "rt", newline="", encoding="utf-8") as src:
                    reader = csv.DictReader(src)
                    if reader.fieldnames != OUTPUT_COLUMNS:
                        raise ValueError(f"Unexpected columns in {path}")
                    for row in reader:
                        if int(row["INPUT_ROW"]) != row_count:
                            raise ValueError(f"Missing or repeated INPUT_ROW {row_count} in {path}")
                        writer.writerow(row)
                        row_count += 1
                        n_scored += int(row["PREDICTION_STATUS"] == "OK")
        if row_count != expected_rows:
            raise RuntimeError(f"Merged {row_count} rows, expected {expected_rows}.")
    return {"all_rows": row_count, "scored": n_scored, "unscored": row_count - n_scored}


def main():
    ap = argparse.ArgumentParser(description="Score DR16Q spectra with the frozen FeLoBAL models.")
    ap.add_argument("input_csv", help="PATH,SURVEY,Z CSV from build_all_QSO_spectra_DR16Q.py")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--training-script", default="train_felobal.py",
                    help="Exact training script used for these models.")
    ap.add_argument("--outdir", default="DR16Q_FeLoBAL_full_predictions")
    ap.add_argument("--chunk-size", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional first N rows; 0 means all rows.")
    ap.add_argument("--merge-only", action="store_true",
                    help="Merge an existing run after checking that every chunk is present.")
    args = ap.parse_args()
    if args.chunk_size < 1 or args.limit < 0:
        ap.error("chunk-size must be positive and limit >= 0")
    inp = Path(args.input_csv).resolve()
    model_dir = Path(args.model_dir).resolve()
    training_script = Path(args.training_script).resolve()
    outdir = Path(args.outdir).resolve()
    validate_input(inp)
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts in {model_dir}: {', '.join(missing)}")
    identity = {
        "format": "full_predictions_v1",
        "input_file": str(inp),
        "input_sha256": file_sha256(inp),
        "model_dir": str(model_dir),
        "model_sha256": {name: file_sha256(model_dir / name) for name in MODEL_FILES},
        "training_script": str(training_script),
        "training_sha256": file_sha256(training_script),
        "chunk_size": args.chunk_size,
        "limit": args.limit,
    }
    chunk_dir = outdir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    check_run_manifest(outdir / "inference_manifest.json", chunk_dir, identity, args.merge_only)

    if not args.merge_only:
        mod = import_training_module(training_script)
        model_bundle = load_models(model_dir, mod)
    print(f"Input: {inp}")
    paths = []
    expected_rows = 0
    for start, chunk in read_chunks(inp, args.chunk_size):
        if args.limit:
            chunk = chunk.iloc[:args.limit - start]
        if chunk.empty:
            break
        stop = start + len(chunk)
        dest = chunk_dir / f"chunk_{start:09d}_{stop:09d}.csv.gz"
        if not dest.is_file():
            if args.merge_only:
                raise RuntimeError(f"Missing prediction chunk {dest.name}. Resume prediction first.")
            pred = make_batch_prediction(chunk, start, mod, *model_bundle)
            with atomic_output(dest) as temp:
                pred.to_csv(temp, index=False, compression="gzip")
            n_scored = int(pred.PREDICTION_STATUS.eq("OK").sum())
            print(f"[{start:,}:{stop:,}] scored={n_scored:,} unscored={len(pred) - n_scored:,}",
                  flush=True)
        paths.append(dest)
        expected_rows = stop
        if args.limit and stop >= args.limit:
            break

    output = outdir / OUTPUT_NAME
    stats = merge_chunks(paths, output, expected_rows)
    print("Done:", json.dumps(stats, ensure_ascii=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
