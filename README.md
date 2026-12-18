# Confidence Is Not Evidence: TAESAN for Evidence-Aware Selective Prediction in Chest X-Rays

**Jiwon Park, Hayoung Oh** · Department of Applied Artificial Intelligence, Sungkyunkwan University  
**ACCV 2026** (Paper ID 740) · [Supplement](supplement/TAESAN_Supplement.pdf) · [Poster](poster/TAESAN_ACCV2026_poster.pdf) · Paper: *link to proceedings coming soon*

> Selective prediction should ask not only *“Is the model confident?”* but also *“Is it looking at the right thing?”*

Among the 20% most confident NIH ChestX-ray14 test predictions, **54.0%** show severe evidence mismatch: their saliency is perturbation-insensitive or concentrated in shortcut-like border regions. **TAESAN** (Trustworthy Acquisition-aware Evidence-grounded Selective AbsteNtion) is a retraining-free, post-hoc selector:

```
s_TAESAN(x) = s_conf(x) + α · F(x) − β · B(x)
```

| Term | Meaning |
|---|---|
| `s_conf` | top-label sigmoid confidence of the frozen classifier |
| `F = Δtop − Δrand` | faithfulness gap: confidence drop when the top-10% Grad-CAM region is occluded, minus the drop under random occlusion |
| `B` | border evidence ratio: Grad-CAM mass in the outer 15% margin / total mass |

Pre-specified weights: **TAESAN-Balanced** (α, β) = (0.7, 0.5), **TAESAN-Evidence** (1.0, 0.5).

## Main results (NIH ChestX-ray14, 25,596 test images, Protocol A)

| Selector (80% coverage) | Accepted error | SEME |
|---|---:|---:|
| Confidence | 0.599 | 0.330 |
| Ensemble-Conf (3 runs) | 0.597 | 0.334 |
| TAESAN-Shuffled (control) | 0.608 | 0.356 |
| **TAESAN-Balanced** | 0.603 | **0.277** |
| **TAESAN-Evidence** | 0.606 | **0.273** |

- SEME −5.3 pp at a 0.4 pp accepted-error cost; AURC-Severe 0.411 → 0.287 (Balanced) / 0.244 (Evidence).
- Independent validation on radiologist lesion boxes (335 cases, 317 patients): SEME-positive predictions put less saliency inside the expert box (0.180 vs 0.275) and depend less on it under attribution-free box occlusion (0.36 vs 0.60).
- The trade-off holds under calibration-fixed thresholds, across 3 backbones, 3 attribution methods, 25 border × deletion settings, and on patient-disjoint MIMIC-CXR splits (−6.0 pp SEME at 80%). The error cost is setting-dependent, so (α, β) should be chosen per deployment (e.g., under an explicit error budget; Supp. Table S8).

## Quick start (CPU, no images needed)

```bash
pip install numpy pandas
python scripts/reproduce_table1.py
python scripts/reproduce_table1.py --nih_labels /path/to/Data_Entry_2017_v2020.csv
```

Without `--nih_labels` it recomputes SEME and AURC-Severe from the released per-image features. With the [public NIH label file](https://nihcc.app.box.com/v/ChestXray-NIHCC) it also reports accepted error.

Use TAESAN with your own model:

```python
from taesan import taesan_score, accept_top_coverage, seme_thresholds, seme, BALANCED

score = taesan_score(conf, F, B, *BALANCED)
accepted = accept_top_coverage(score, coverage=0.8)
th = seme_thresholds(F_ref, B_ref)
print(seme(F, B, accepted, th))
```

`taesan.border_ratio(saliency_map)` computes `B` from a saliency map; `F` needs two forward passes per image (top-region and random-region occlusion), as in `legacy/rebuttal/17_compute_gradcam_f_b.py`.

## Repository layout

| Path | Contents |
|---|---|
| `taesan/` | Core functions: score, Protocol A/B selection, SEME, CEM, risk–coverage |
| `scripts/reproduce_table1.py` | CPU reproduction of the main numbers |
| `scripts/camera_ready/` | Scripts behind every camera-ready number (run order below) |
| `legacy/rebuttal/` | Training, Grad-CAM / HiResCAM / Grad-CAM++ feature extraction, review-phase analyses |
| `results/tables/` | Raw CSVs and logs behind every number in the paper and supplement |
| `results/rebuttal_tables/` | Additional review-phase analyses |
| `results/features_nih/` | Per-image confidence, top label, F, B, Δtop, Δrand for NIH calibration/test images, per backbone/attribution setting |
| `results/predictions_nih/` | 14-class sigmoid outputs of the three DenseNet121 runs (row order = `features_nih/gradcam_fb_test.csv`) |
| `results/splits_nih.csv` | Patient-level train / calibration / test split |
| `supplement/` | Supplementary PDF and its LaTeX source |
| `figures/` | Figures of the paper and supplement |

### Paper / supplement → source files (`results/tables/`)

| Item | File |
|---|---|
| Table 1, Fig. 2–4 | `FINAL_table1.csv`, `FINAL_NUMBERS.txt` |
| S1 class-conditioned | `S3_class_conditioned.csv` |
| S2 calibration-fixed | `S2_calibration_fixed_sweep.csv`, `S2_nested.csv` |
| S3 backbone × attribution | `A1_matrix_long.csv` |
| S4 MIMIC-CXR | `A2_mimic_recal_conditions.csv` |
| S5 border × deletion | `B1_border_deletion_grid.csv` |
| S6 radiologist boxes | `S1_seme_vs_endpoints.csv`, `S1_decomposition.csv`, `S1_spearman.csv`, `EXTRA_A_border_validation.csv`, `cr_box_occlusion.csv` |
| S7 weight grid | `S0_weight_selection_on_cal.csv`, `SUMMARY.txt` |
| S8 error budget | `EXTRA_B_error_budget.csv` |
| Ensemble rows of Table 1 | `EXTRA_C_ensemble.csv` |

## Full reproduction (GPU)

The scripts read data and checkpoints from `$TAESAN_ROOT` (default `./data`) and write exports to `$TAESAN_EXPORT` (default `./export`):

```
$TAESAN_ROOT/
  nih_chestxray14/      # NIH ChestX-ray14 images + metadata
  mimic_cxr/            # MIMIC-CXR-JPG (PhysioNet credentialed access)
  checkpoints/          # trained classifiers
  taesan_rebuttal/      # working directory used by the scripts
```

Order (`scripts/camera_ready/`): `cr_box_occlusion.py` → `cr_analysis.py` → `cr_final.py` → `cr_extra.py` → `cr_fig5.py`, `cr_supp.py`.
Training and feature extraction live in `legacy/rebuttal/` (e.g. `14_train_densenet121_nih.py`, `17_compute_gradcam_f_b.py`). Model weights are not included in this repository. `requirements-full.txt` lists the full environment used.

## Data

- **NIH ChestX-ray14**: publicly available; per-image derived features and predictions are released here.
- **MIMIC-CXR**: requires PhysioNet credentialing. Only aggregate MIMIC results are released; no per-image MIMIC data are included.

## Citation

```bibtex
@inproceedings{park2026taesan,
  title     = {Confidence Is Not Evidence: {TAESAN} for Evidence-Aware Selective Prediction in Chest X-Rays},
  author    = {Park, Jiwon and Oh, Hayoung},
  booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}
```

Contact: orilove1@g.skku.edu
