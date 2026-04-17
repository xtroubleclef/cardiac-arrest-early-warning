# Cardiac Arrest Early Warning System

End-to-end ICU deterioration detection pipeline benchmarked against NEWS2. Preliminary validation on MIMIC-III Clinical Database Demo: **AUROC 0.703 vs NEWS2 0.659. Sensitivity at 80% specificity: 47.7% vs 34.1% (+13.6 percentage points).**

**A. Soledad Rosario** · [github.com/xtroubleclef](https://github.com/xtroubleclef)

---

## The problem

In-hospital cardiac arrest has <30% survival. The physiological deterioration signal exists in vitals hours before the event — but current clinical practice uses NEWS2 (National Early Warning Score 2), a point-in-time score calculated manually and episodically. A continuous model running on the same data stream changes the detection window from reactive to anticipatory.

---

## Preliminary results

**Dataset:** MIMIC-III Clinical Database Demo (MIT PhysioNet) — 132 ICU stays, 44 in-hospital deaths  
**Evaluation:** Leave-one-out cross-validation  
**Outcome:** In-hospital mortality

| Model | AUROC | Sensitivity @ 80% specificity |
|---|---|---|
| Random Forest | **0.703** | **47.7%** |
| Logistic Regression | 0.701 | 45.5% |
| NEWS2 (baseline) | 0.659 | 34.1% |

Delta vs NEWS2: **+0.044 AUROC · +13.6 percentage points sensitivity at fixed specificity**

Results consistent with published MIMIC-based deterioration modeling ranges (AUROC ~0.65–0.75, Churpek et al. 2016).

Full-scale validation on MIMIC-IV (40,000+ patients) in progress — PhysioNet credentialing submitted.

---

## Pipeline

```
chartevents (HR, RR, SpO2, SBP, Temp, GCS)
    ↓
hourly vital sign aggregation + plausibility filtering
    ↓
rolling feature windows (1h, 2h, 4h, 6h before event)
    ↓
NEWS2 computed from scratch (RCP 2017 specification)
    ↓
logistic regression + random forest (5-fold CV / LOO-CV)
    ↓
AUROC + sensitivity @ 80% specificity vs NEWS2 benchmark
```

Built and validated independently, including full NEWS2 clinical baseline implementation.

---

## Repository contents

```
cardiac_pipeline.py      # Full MIMIC-IV pipeline (argparse CLI)
run_synthetic.py         # Synthetic validation on realistic ICU distributions
README.md
results/
  fig_mimic3_demo.png    # ROC curves + AUROC — real MIMIC-III data
  fig1_auroc_comparison.png  # Synthetic validation figures
```

> **Note:** No MIMIC data is included. The PhysioNet Data Use Agreement prohibits redistribution.

---

## Installation

```bash
pip install pandas numpy scipy scikit-learn matplotlib
```

---

## Running on MIMIC-IV

### 1. Get data access

1. Create account at [physionet.org](https://physionet.org)
2. Complete CITI human subjects research training (~2 hours, free)
3. Apply for credentialing at `physionet.org/settings/credentialing/`
4. Sign the MIMIC-IV Data Use Agreement
5. Download via PhysioNet or BigQuery (recommended for large files)

**Required files:**
```
mimic-iv/
  hosp/
    admissions.csv.gz
    patients.csv.gz
    diagnoses_icd.csv.gz
  icu/
    icustays.csv.gz
    chartevents.csv.gz    # ~30GB uncompressed — use cloud access
```

### 2. Run

```bash
# Full run
python cardiac_pipeline.py --mimic_dir /path/to/mimic-iv/

# Fast test on subset
python cardiac_pipeline.py --mimic_dir /path/to/mimic-iv/ --max_stays 1000

# Specific detection windows
python cardiac_pipeline.py --mimic_dir /path/to/mimic-iv/ --hours 2 6
```

### 3. Synthetic validation (no data needed)

```bash
python run_synthetic.py
```

Generates AUROC results and figures on synthetic ICU data following MIMIC-IV distributions. Used to validate pipeline methodology independently of data access.

---

## NEWS2 implementation

NEWS2 (Royal College of Physicians, 2017) scores 6 parameters:

| Parameter | 3 pts | 2 pts | 1 pt | 0 pts |
|---|---|---|---|---|
| Respiration rate | ≤8 or ≥25 | — | 9–11 or 21–24 | 12–20 |
| SpO₂ | ≤91% | 92–93% | 94–95% | ≥96% |
| Systolic BP | ≤90 or ≥220 | 91–100 | 101–110 | 111–219 |
| Temperature (°C) | ≤35.0 | — | 35.1–36.0 or ≥39.1 | 36.1–38.0 |
| Heart rate | ≤40 or ≥131 | — | 41–50 or 91–110 | 51–90 |
| Consciousness | Any impairment | — | — | Alert |

Implemented from scratch in `news2_score()` — no external dependency.

---

## Methodology

- Vitals extracted using validated MIMIC itemids (CareVue + MetaVision)
- Plausibility filters per vital sign
- Hourly aggregation: mean, min, max, std, last value
- Leave-one-out CV for demo dataset (n=132); 5-fold stratified CV for full MIMIC-IV
- Median imputation within fold (no data leakage)
- Controls matched from same ICU stay, >12h before event

---

## Limitations

- **Small n:** MIMIC-III demo = 100 patients. Directionally consistent with literature; not conclusive. Full MIMIC-IV validation pending.
- **Outcome proxy:** In-hospital death used as primary outcome in demo. True cardiac arrest timing is a subset — introduces label noise.
- **Single center:** Beth Israel Deaconess Medical Center. External generalizability unvalidated.
- **Hourly vitals:** No waveform or continuous monitoring data.
- **Retrospective:** Prospective clinical validation required before any clinical use.

---

## References

Johnson AEW, et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1.

Royal College of Physicians (2017). National Early Warning Score (NEWS) 2. London: RCP.

Churpek MM, et al. (2016). Multicenter comparison of machine learning methods and conventional regression for predicting clinical deterioration. *Critical Care Medicine*, 44(2), 368–374.

---

## Status

- [x] Pipeline built and validated (synthetic + MIMIC-III demo)
- [x] NEWS2 baseline implemented from specification
- [x] MIMIC-III Clinical Database Demo — preliminary results
- [ ] PhysioNet MIMIC-IV credentialing — submitted, access expected ~1 week
- [ ] Full MIMIC-IV validation (40,000+ patients)
- [ ] Clinical collaborator (funded milestone)
- [ ] IRB on retrospective EHR data (funded milestone)
- [ ] Pilot deployment — research-based veterinary specialty hospital

---

*Not for clinical use. Research pipeline only.*
