# Variable dictionary and private input contract

This document defines variables; it contains no participant rows or observed
individual values. Column order and numeric dtypes are specified separately
in `input_schema.json`. Each private target CSV has those 25 columns followed
by `target_label`. Final analytic rows are complete. Row order is held privately
and must match the analytical source for exact cross-validation reproduction.

| Variable | Source | Definition / unit |
|---|---|---|
| Toplam_Gorev_Suresi | LearnMate | Sum of question total durations, seconds |
| Ortalama_Sure | LearnMate | Mean question duration, seconds |
| Medyan_Sure | LearnMate | Median question duration, seconds |
| Std_Sure | LearnMate | Sample SD of question duration, seconds, ddof=1 |
| Toplam_Dogru | LearnMate | Number of correct final responses |
| Dogruluk_Orani | LearnMate | Correct final responses / questions with valid correctness records |
| Toplam_Cevap_Degistirme | LearnMate | Sum of response changes after the initial selection |
| IlkTiklama_Dogru_Sayisi | LearnMate | Count of correct initial selections |
| Yanlistan_Dogruya | LearnMate | Count of initial-incorrect to final-correct response transitions |
| Dogrudan_Yanlisa | LearnMate | Count of initial-correct to final-incorrect response transitions |
| Tereddut_Orani | LearnMate | Sum of first-selection times / sum of total question durations |
| Durtusellik_Indeksi | LearnMate | Mean of initial-incorrect proportion, any-response-change proportion and correct-to-incorrect proportion |
| Sinif | Demographic | Recorded school grade; categorical values 2, 3, 4, 5; not age |
| Cinsiyet | Demographic | Recorded sex coding: 0 male, 1 female; categorical |
| Vanderbilt_Toplam | Teacher | Sum of 28 symptom items, 0–84; attention and behavior |
| Vanderbilt_Dikkatsizlik | Teacher | Sum of items 1–9, 0–27 |
| Vanderbilt_HiperDurt | Teacher | Sum of items 10–18, 0–27 |
| BCDO_Toplam | Teacher | Sum of 12 items, 12–48 |
| BCDO_HayallereDalma | Teacher | Sum of items 1–5, 5–20 |
| BCDO_Yavaslik | Teacher | Sum of items 6–12, 7–28 |
| Mukemmeliyetcilik_Toplam | Student | Sum of 18 scored perfectionism items, 0–72 |
| Mukemmeliyetcilik_Kendine | Student | Current self-oriented grouping, nine items, 0–36; see reliability item key |
| Mukemmeliyetcilik_Sosyal | Student | Current socially prescribed grouping, nine items, 0–36; see reliability item key |
| OgrenciDEHB_Toplam | Student | Sum of 24 scored items, 24–96 |
| Kaygi_Toplam | Student | Sum of 38 scored anxiety items, 0–114 |
| target_label | Scale-derived | Binary research category for the relevant target; 1=positive category, 0=other |

There are 64 task questions (eight activities with eight questions each) in the
final task records. `tez_ml/features.py` defines the process transformations as
pure functions. Durations describe task records, not total administration time.
The psychological indicator labels are operational names; they do not alone
establish construct validity.

The five analytical targets correspond to the following recorded research rules:

| CSV target key | Scale total for label construction | Positive rule |
|---|---|---|
| teacher_adhd | Vanderbilt_Toplam | Total ≥ 6 |
| teacher_bcdo | BCDO_Toplam | Total ≥ 20 |
| anxiety | Kaygi_Toplam | Total ≥ 54 |
| student_adhd | OgrenciDEHB_Toplam | Total ≥ 52 |
| perfectionism | Mukemmeliyetcilik_Toplam | Total ≥ 51 |

These reproduce the research labels; they are not clinical diagnostic cutoffs
or a recommendation for screening use. The respective target scale is excluded
from its model's predictors. Exact target-specific candidate lists are in
`tez_ml/config.py`. Keeping all numeric columns in the private source CSV does
not imply that all are used in each model.

## Private scored-item files for alpha

`run_reliability.py` accepts these five CSV files **outside the repository**:
`vanderbilt_items.csv` (28 items), `bcdo_items.csv` (12),
`perfectionism_items.csv` (18), `student_adhd_items.csv` (24),
`anxiety_items.csv` (38). Column names must be `Soru1` through `SoruN`, in order,
without identifier columns. Supply already scored, complete responses from the
final analytical sample; no item recoding or missing-value imputation is
performed. Subscale indices follow the existing analysis and are recorded in
`reliability_item_keys.json`, without distributing copyrighted item text.

```bash
python -B run_reliability.py --input-dir /secure/private_items --output-dir /secure/new_alpha_results
```

The source-relationship helper `tez_ml/source_relationships.py` computes aligned
binary target intersections, positive-target frequencies and demographic
distributions **in memory only**. These private computations can yield small
cells; their detailed tables are deliberately absent from the public results.
