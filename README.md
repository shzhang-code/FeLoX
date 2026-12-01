cat > README.md <<'MARKDOWN'
# FeLoX

FeLoBAL eXplorer (FeLoX) identifies candidate iron low-ionization broad absorption line (FeLoBAL) quasars for visual inspection. It reconstructs the spectral continuum with principal component analysis (PCA), measures 40 ultraviolet absorption features, and applies two XGBoost classifiers. The binary classifier ranks spectra for inspection. The auxiliary classifier distinguishes non-BAL, HiBAL, LoBAL, and FeLoBAL spectra.

## Catalog and survey data

| File | Contents |
| --- | --- |
| [`FeLoBAL_final_catalog.csv`](FeLoBAL_final_catalog.csv) | Catalog of visually confirmed FeLoBAL spectra. Each row represents one observation, identified by plate, MJD, and fiber ID. A quasar may have multiple observations. |
| `DR16Q_all_z0p4_3p4.csv` | Input list of primary and repeat SDSS/BOSS spectra associated with quasars in the SDSS DR16 quasar catalog (DR16Q), covering 0.4 ≤ z ≤ 3.4. |
| `DR16Q_all_predictions.csv.gz` | Full prediction table with one row per input spectrum. It includes processing status, wavelength-coverage diagnostics, and classifier scores for spectra with valid predictions. |

The final catalog is in the repository. The DR16Q input list and full prediction table are distributed through [GitHub Releases](https://github.com/shzhang-code/FeLoX/releases). Both can be analyzed directly without downloading the spectral FITS files.

## Reproduce the DR16Q candidate selection

The DR16Q search used the binary score `P_FELOBAL_DIRECT` and the validation-derived threshold `t90 = 0.612156`. The separate column `P_FELOBAL_MULTI` gives the FeLoBAL score from the four-class classifier.

The following Python example reads the compressed prediction table, selects spectra with valid predictions, and writes the candidates in descending order of binary score.

```python
import pandas as pd

columns = ["PATH", "SURVEY", "Z", "PREDICTION_STATUS", "P_FELOBAL_DIRECT"]
scores = pd.read_csv("DR16Q_all_predictions.csv.gz", usecols=columns)

selected = (
    scores["PREDICTION_STATUS"].eq("OK")
    & scores["P_FELOBAL_DIRECT"].ge(0.612156)
)
candidates = scores.loc[selected].sort_values("P_FELOBAL_DIRECT", ascending=False)
candidates.to_csv("DR16Q_t90_candidates.csv", index=False)
print(f"{len(candidates):,} candidate spectra")
```

Of 916,156 input spectra, 913,508 received valid predictions. The cut selected **3,918 spectra** for inspection. Visual inspection confirmed **701 spectra of 537 quasars** in this search. The subscript in `t90` refers to the 90% recall target on the validation subset. The completeness of the DR16Q search has not been independently measured.

## Run the frozen models

The paper analysis used Python 3.9.21. To install the dependencies in a Python 3.9 environment, run

```bash
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.6.1 \
  xgboost==2.1.4 astropy==6.0.1 pandas joblib tqdm
```

Place `DR16Q_all_z0p4_3p4.csv` in the repository root. In your working copy, adjust `PATH` to point to the spectral FITS files on your system, preserving the survey identifier (`SURVEY`) and redshift (`Z`). To run inference with the models used in the paper, execute the following command from the repository root.

```bash
python predict_FeLoBAL_DR16Q.py DR16Q_all_z0p4_3p4.csv \
  --model-dir felobal_model_RANDOM \
  --training-script train_felobal.py \
  --outdir FeLoX_predictions \
  --chunk-size 1000
```

The prediction script uses the preprocessing and feature definitions in `train_felobal.py`. Use a new output directory when changing the input list or model. The script `build_all_QSO_spectra_DR16Q.py` is included for rebuilding the survey input list.

## Training and internal evaluation

`FeLoBAL_fourclass_training.txt` is a whitespace-delimited table with columns `PATH SURVEY Z LABEL`. The labels apply to individual spectra.

| Label | Spectral class |
| --- | --- |
| 0 | non-BAL |
| 1 | HiBAL |
| 2 | LoBAL |
| 3 | FeLoBAL |

All observations of a given source were assigned to the same subset. Of 5,003 labeled SDSS, BOSS, and DESI spectra, 4,981 passed the iron-region coverage cut. The training, validation, and test subsets contained 3,568, 699, and 714 usable spectra, respectively.

To retrain with the seed recorded for the paper, adjust the FITS paths in a working copy of the training table and write the new fit to a separate directory.

```bash
python train_felobal.py FeLoBAL_fourclass_training.txt \
  --seed 1659275085 \
  --outdir felobal_model_retrained
```

The binary classifier achieved average precision of 0.9780 on validation and 0.9528 on test. These values describe internal performance on labels refined through visual review informed by earlier model predictions.

### Files in `felobal_model_RANDOM/`

| Files | Purpose |
| --- | --- |
| `config.json`, `run_manifest.json` | Run settings, recorded seed, training-input identity, and source-grouping policy. |
| `continuum_pca.joblib`, `feature_columns.json` | Fitted continuum PCA and the ordered list of classifier inputs. |
| `felobal_binary_xgb.json`, `multiclass_xgb.json` | Frozen binary and four-class classifiers. |
| `felobal_recall_thresholds.json` | Binary decision thresholds selected on the validation subset. |
| `split_assignments.csv`, `excluded_spectra.csv` | Subset assignments for the labeled spectra and the 22 spectra excluded after splitting. |
| `features_all.csv.gz` | Extracted features and quality diagnostics for the labeled sample. |
| `training_predictions.csv.gz` | Per-spectrum scores and predictions for the usable training, validation, and test spectra. |
| `metrics.json`, `confusion_multiclass.csv` | Internal evaluation metrics and the four-class test confusion matrix. |
MARKDOWN
