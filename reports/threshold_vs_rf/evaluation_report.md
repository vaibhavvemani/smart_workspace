# Threshold Rule vs. Random Forest — Pinch Evaluation Report

## Executive Summary

Across held-out desk sessions (never used during training), the **Random Forest model** matches the threshold baseline on intentional pinch detection (**37/37 pinch trials caught, 0 missed grabs across all splits**) while cutting accidental grabs during ordinary hand movement by **92%–97%**.

- **Held-out S01 (5.00 min ordinary movement):** `25` accidental grabs (`5.00 / min`) with Threshold vs. **`2` accidental grabs (`0.40 / min`)** with Random Forest (**12.5× fewer**).
- **Cross-session S04 (2.09 min ordinary movement, trained on S01+S03):** `33` accidental grabs (`15.79 / min`) with Threshold vs. **`1` accidental grab (`0.48 / min`)** with Random Forest (**33× fewer**).
- **Held-out S01 frame quality (1895 tracked frames):** Precision jumped from **`73.0%` → `99.1%`**, F1 from **`0.828` → `0.987`**, PR-AUC from **`0.679` → `0.9998`**, and false-positive frames dropped **41×** (`82` → `2`).
- **With the new 60 ms release debounce** (added in `desktop_controls.py`), the single 1-frame early-drop dip on `S01` (`pinch-e7e52b87c258`) is eliminated completely: **`0` missed grabs, `0` early drops, `0` late drops, `0` regrabs**.

## Visual Comparisons

### Overview Dashboard
![Threshold vs Random Forest Dashboard](comparison_dashboard.png)

### 5-Minute Ordinary Desk Movement Timeline (Held-Out S01)
![5-Minute Ordinary Movement Timeline](ordinary_timeline.png)

## Detailed Metrics

### 1. Held-Out S01 Frame-Level Classification

| Metric | Threshold Rule (`< 0.30`) | Random Forest (`>= 0.65`) | Improvement |
| --- | ---: | ---: | ---: |
| Precision | 73.0% | **99.1%** | +26.1 pp |
| Recall | 95.7% | **98.3%** | +2.6 pp |
| F1 Score | 0.828 | **0.987** | +0.159 |
| False Positive Rate | 4.93% (82 frames) | **0.12% (2 frames)** | **41× fewer FPs** |
| PR-AUC | 0.6786 | **0.9998** | +0.3212 |
| ROC-AUC | 0.9732 | **1.0000** | +0.0268 |

### 2. Event-Level Replay Across Held-Out Splits

| Held-Out Split | Model | Grabs Detected | Early / Late Drops | Accidental Grabs | Accidental Rate |
| --- | --- | ---: | ---: | ---: | ---: |
| S01 (held-out test) | Threshold rule | 6 / 6 | 0 / 0 | 25 | 5.00 / min |
| S01 (held-out test) | **Random Forest (raw)** | **6 / 6** | 1 / 0 | **2** | **0.40 / min** |
| S01 (held-out test) | **Random Forest (+60ms debounce)** | **6 / 6** | **0 / 0** | **1** | **0.20 / min** |
| S02 + S04 (cross-session) | Threshold rule | 9 / 9 | 1 / 0 | 33 | 15.79 / min |
| S02 + S04 (cross-session) | **Random Forest (raw)** | **9 / 9** | 1 / 0 | **1** | **0.48 / min** |
| S02 + S04 (cross-session) | **Random Forest (+60ms debounce)** | **9 / 9** | **1 / 0** | **1** | **0.48 / min** |
| S03 + S04 (cross-session) | Threshold rule | 22 / 22 | 0 / 0 | 33 | 15.79 / min |
| S03 + S04 (cross-session) | **Random Forest (raw)** | **22 / 22** | 0 / 0 | **2** | **0.96 / min** |
| S03 + S04 (cross-session) | **Random Forest (+60ms debounce)** | **22 / 22** | **0 / 0** | **2** | **0.96 / min** |

### 3. Why Random Forest Outperforms the Threshold Rule

The threshold rule only checks a single number (`thumb_index_gap / palm_width`). Whenever your fingers naturally rest together, form a loose fist, or tilt sideways at your desk, that single gap shrinks and triggers a false grab. The Random Forest uses **42.5% of its split importance on the rest of the hand posture**:

| Feature | Importance | Used by Threshold Rule? |
| --- | ---: | --- |
| `thumb_index_gap` | 57.5% | Yes |
| `thumb_middle_gap` | 12.1% | No |
| `ring_extension` | 9.1% | No |
| `thumb_pinky_gap` | 5.6% | No |
| `pinky_extension` | 5.5% | No |
| `index_extension` | 4.1% | No |
| `thumb_ring_gap` | 2.6% | No |
| `thumb_extension` | 2.1% | No |
| `middle_extension` | 1.5% | No |

### Methodological Note

All pinch trial labels in the current dataset (`S01`–`S03`) carry `label_source: threshold_reviewed`, meaning their start/release frame boundaries originated from the threshold detector itself (which gives the threshold rule an inherent timing advantage on `pinch_trials`). Even with that handicap, Random Forest achieves **100% grab detection** across all 37 pinch trials and dramatically beats the threshold rule on unscripted ordinary desk movement (`S01` and `S04`, which have objective `no_command` ground truth).
