"""
Cardiac Arrest Early Warning System
=====================================
Pre-arrest deterioration detection using MIMIC-IV ICU data.
Benchmarks against NEWS2 (National Early Warning Score 2).

Author: A. Soledad Rosario — github.com/xtroubleclef

Dataset: MIMIC-IV (PhysioNet credentialed access required)
Reference: Johnson et al. (2023) MIMIC-IV, a freely accessible electronic
           health record dataset. Scientific Data.

Pipeline:
  1. Load MIMIC-IV chartevents, admissions, patients, icustays
  2. Extract vitals (HR, RR, SpO2, SBP, Temp, consciousness)
  3. Identify cardiac arrest events (ICD codes + chart flags)
  4. Build rolling feature windows at 1h, 2h, 4h, 6h prior to event
  5. Compute NEWS2 score as baseline comparator
  6. Train deterioration model (logistic regression + random forest)
  7. Compare AUROC, sensitivity at fixed specificity vs NEWS2
  8. Generate figures for pitch deck

Run:
  python cardiac_pipeline.py --mimic_dir /path/to/mimic-iv/

Requirements:
  pip install pandas numpy scipy scikit-learn lifelines matplotlib seaborn
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── constants ──────────────────────────────────────────────────────────────────

# MIMIC-IV itemids for vitals (chartevents)
ITEMIDS = {
    "heart_rate":        [220045],
    "resp_rate":         [220210, 224690],
    "spo2":              [220277],
    "sbp":               [220179, 220050],
    "dbp":               [220180, 220051],
    "temp_c":            [223762, 226329],
    "temp_f":            [223761],
    "gcs_total":         [223900, 223901, 220739],
    "gcs_eye":           [220739],
    "gcs_verbal":        [223900],
    "gcs_motor":         [223901],
}
ALL_ITEMIDS = [i for ids in ITEMIDS.values() for i in ids]

# ICD codes for cardiac arrest
ARREST_ICD9  = ["4275", "42741", "42742", "42751", "42761", "42769"]
ARREST_ICD10 = ["I469", "I4601", "I4602", "I4609", "I4671", "I4672",
                 "I4679", "I468", "I4681", "I4689"]

# NEWS2 scoring thresholds
def news2_score(hr, rr, spo2, sbp, temp, avpu_alert=True):
    """
    Compute NEWS2 score from vitals.
    avpu_alert: True if patient is Alert (A on AVPU scale)
    Returns integer score 0-20.
    Reference: Royal College of Physicians, 2017.
    """
    score = 0

    # Respiration rate
    if pd.isna(rr): pass
    elif rr <= 8:    score += 3
    elif rr <= 11:   score += 1
    elif rr <= 20:   score += 0
    elif rr <= 24:   score += 2
    else:            score += 3

    # SpO2 (Scale 1 — no hypercapnic respiratory failure)
    if pd.isna(spo2): pass
    elif spo2 <= 91:  score += 3
    elif spo2 <= 93:  score += 2
    elif spo2 <= 95:  score += 1
    else:             score += 0

    # Systolic BP
    if pd.isna(sbp): pass
    elif sbp <= 90:   score += 3
    elif sbp <= 100:  score += 2
    elif sbp <= 110:  score += 1
    elif sbp <= 219:  score += 0
    else:             score += 3

    # Temperature (°C)
    if pd.isna(temp): pass
    elif temp <= 35.0:  score += 3
    elif temp <= 36.0:  score += 1
    elif temp <= 38.0:  score += 0
    elif temp <= 39.0:  score += 1
    else:               score += 2

    # Heart rate
    if pd.isna(hr): pass
    elif hr <= 40:   score += 3
    elif hr <= 50:   score += 1
    elif hr <= 90:   score += 0
    elif hr <= 110:  score += 1
    elif hr <= 130:  score += 2
    else:            score += 3

    # Consciousness (AVPU — Alert = 0, any other = 3)
    if not avpu_alert:
        score += 3

    return score


# ── data loading ───────────────────────────────────────────────────────────────

def load_mimic(mimic_dir: Path):
    """Load required MIMIC-IV tables."""
    d = mimic_dir

    print("Loading MIMIC-IV tables...")

    # Core tables
    admissions = pd.read_csv(d / "hosp/admissions.csv.gz",
                             usecols=["subject_id","hadm_id","admittime",
                                      "dischtime","deathtime","hospital_expire_flag"],
                             parse_dates=["admittime","dischtime","deathtime"])

    patients = pd.read_csv(d / "hosp/patients.csv.gz",
                           usecols=["subject_id","gender","anchor_age","dod"],
                           parse_dates=["dod"])

    icustays = pd.read_csv(d / "icu/icustays.csv.gz",
                           usecols=["subject_id","hadm_id","stay_id",
                                    "intime","outtime","los"],
                           parse_dates=["intime","outtime"])

    print(f"  Admissions: {len(admissions):,}")
    print(f"  ICU stays:  {len(icustays):,}")

    # Diagnoses — find cardiac arrest admissions
    diagnoses = pd.read_csv(d / "hosp/diagnoses_icd.csv.gz",
                            usecols=["subject_id","hadm_id","icd_code","icd_version"])

    arrest_hadm = diagnoses[
        (diagnoses["icd_code"].isin(ARREST_ICD9 + ARREST_ICD10))
    ]["hadm_id"].unique()
    print(f"  Cardiac arrest admissions (ICD): {len(arrest_hadm):,}")

    # Chartevents — vitals only (large file, filter on load)
    print("  Loading chartevents (vitals only — this takes a few minutes)...")
    charts = pd.read_csv(
        d / "icu/chartevents.csv.gz",
        usecols=["subject_id","hadm_id","stay_id","itemid","charttime","valuenum"],
        parse_dates=["charttime"],
        dtype={"valuenum": float},
    )
    charts = charts[charts["itemid"].isin(ALL_ITEMIDS)].copy()
    print(f"  Chartevents (vitals): {len(charts):,} rows")

    return admissions, patients, icustays, diagnoses, arrest_hadm, charts


# ── feature engineering ────────────────────────────────────────────────────────

def build_vitals_wide(charts: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot chartevents to wide format: one row per (stay_id, hour).
    Takes median within each hour for each vital.
    """
    # Map itemids to vital names
    itemid_map = {}
    for name, ids in ITEMIDS.items():
        for i in ids:
            itemid_map[i] = name

    charts = charts.copy()
    charts["vital"] = charts["itemid"].map(itemid_map)
    charts["hour"] = charts["charttime"].dt.floor("h")

    # Convert Fahrenheit to Celsius
    f_mask = charts["vital"] == "temp_f"
    charts.loc[f_mask, "valuenum"] = (charts.loc[f_mask, "valuenum"] - 32) * 5/9
    charts.loc[f_mask, "vital"] = "temp_c"

    # Plausibility filters
    filters = {
        "heart_rate": (20, 300),
        "resp_rate":  (4, 60),
        "spo2":       (60, 100),
        "sbp":        (40, 300),
        "dbp":        (20, 200),
        "temp_c":     (28, 45),
        "gcs_total":  (3, 15),
    }
    for vital, (lo, hi) in filters.items():
        mask = charts["vital"] == vital
        charts.loc[mask & ((charts["valuenum"] < lo) | (charts["valuenum"] > hi)),
                   "valuenum"] = np.nan

    vitals_wide = (
        charts.groupby(["stay_id", "hour", "vital"])["valuenum"]
        .median()
        .unstack("vital")
        .reset_index()
    )
    return vitals_wide


def build_windows(vitals_wide: pd.DataFrame,
                  arrest_times: pd.DataFrame,
                  hours_before: list = [1, 2, 4, 6]) -> pd.DataFrame:
    """
    For each arrest event, extract rolling vital windows at N hours before.
    Also sample matched non-arrest windows from same stay.
    Returns labeled dataset.
    """
    records = []

    for _, row in arrest_times.iterrows():
        stay_id = row["stay_id"]
        t_arrest = row["arrest_time"]

        stay_vitals = vitals_wide[vitals_wide["stay_id"] == stay_id].copy()
        if len(stay_vitals) < 2:
            continue

        for h in hours_before:
            t_window_end = t_arrest - pd.Timedelta(hours=h)
            t_window_start = t_window_end - pd.Timedelta(hours=4)

            window = stay_vitals[
                (stay_vitals["hour"] >= t_window_start) &
                (stay_vitals["hour"] <= t_window_end)
            ]

            if len(window) == 0:
                continue

            # Aggregate vitals in window
            rec = {
                "stay_id": stay_id,
                "hours_before": h,
                "label": 1,  # pre-arrest
            }
            for vital in ["heart_rate","resp_rate","spo2","sbp","dbp","temp_c","gcs_total"]:
                if vital in window.columns:
                    rec[f"{vital}_mean"] = window[vital].mean()
                    rec[f"{vital}_min"]  = window[vital].min()
                    rec[f"{vital}_max"]  = window[vital].max()
                    rec[f"{vital}_std"]  = window[vital].std()
                    rec[f"{vital}_last"] = window[vital].iloc[-1] if len(window) else np.nan
                else:
                    for suffix in ["mean","min","max","std","last"]:
                        rec[f"{vital}_{suffix}"] = np.nan

            # NEWS2 from last values
            rec["news2"] = news2_score(
                hr=rec.get("heart_rate_last"),
                rr=rec.get("resp_rate_last"),
                spo2=rec.get("spo2_last"),
                sbp=rec.get("sbp_last"),
                temp=rec.get("temp_c_last"),
                avpu_alert=True  # default — GCS 15 equivalent
            )
            records.append(rec)

        # Matched controls: random windows from same stay, >12h before arrest
        control_pool = stay_vitals[
            stay_vitals["hour"] < (t_arrest - pd.Timedelta(hours=12))
        ]
        if len(control_pool) >= 4:
            sample_hours = control_pool["hour"].sample(
                min(len(hours_before), len(control_pool)),
                random_state=42
            )
            for t_ctrl in sample_hours:
                window = stay_vitals[
                    (stay_vitals["hour"] >= t_ctrl - pd.Timedelta(hours=4)) &
                    (stay_vitals["hour"] <= t_ctrl)
                ]
                if len(window) == 0:
                    continue
                rec = {"stay_id": stay_id, "hours_before": -1, "label": 0}
                for vital in ["heart_rate","resp_rate","spo2","sbp","dbp","temp_c","gcs_total"]:
                    if vital in window.columns:
                        rec[f"{vital}_mean"] = window[vital].mean()
                        rec[f"{vital}_min"]  = window[vital].min()
                        rec[f"{vital}_max"]  = window[vital].max()
                        rec[f"{vital}_std"]  = window[vital].std()
                        rec[f"{vital}_last"] = window[vital].iloc[-1] if len(window) else np.nan
                    else:
                        for suffix in ["mean","min","max","std","last"]:
                            rec[f"{vital}_{suffix}"] = np.nan
                rec["news2"] = news2_score(
                    hr=rec.get("heart_rate_last"),
                    rr=rec.get("resp_rate_last"),
                    spo2=rec.get("spo2_last"),
                    sbp=rec.get("sbp_last"),
                    temp=rec.get("temp_c_last"),
                )
                records.append(rec)

    return pd.DataFrame(records)


# ── modeling ───────────────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, hours_before: int = 6):
    """
    Train logistic regression + random forest on windows N hours before arrest.
    Compare AUROC, sensitivity @ 80% specificity vs NEWS2.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer

    sub = df[df["hours_before"].isin([hours_before, -1])].copy()
    feature_cols = [c for c in sub.columns
                    if c not in ["stay_id","hours_before","label","news2"]]

    X = sub[feature_cols].values
    y = sub["label"].values
    news2 = sub["news2"].values

    if len(np.unique(y)) < 2 or y.sum() < 10:
        print(f"  Insufficient events for {hours_before}h window")
        return None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Logistic regression
    lr_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("clf",    LogisticRegression(max_iter=500, random_state=42,
                                      class_weight="balanced")),
    ])
    lr_probs = cross_val_predict(lr_pipe, X, y, cv=cv, method="predict_proba")[:,1]

    # Random forest
    rf_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf",    RandomForestClassifier(n_estimators=200, max_depth=6,
                                          class_weight="balanced", random_state=42,
                                          n_jobs=-1)),
    ])
    rf_probs = cross_val_predict(rf_pipe, X, y, cv=cv, method="predict_proba")[:,1]

    # AUROC
    lr_auc  = roc_auc_score(y, lr_probs)
    rf_auc  = roc_auc_score(y, rf_probs)
    n2_auc  = roc_auc_score(y, news2)

    # Sensitivity at 80% specificity
    def sens_at_spec(y_true, scores, target_spec=0.80):
        fpr, tpr, _ = roc_curve(y_true, scores)
        spec = 1 - fpr
        # find threshold where spec >= target
        idx = np.where(spec >= target_spec)[0]
        if len(idx) == 0:
            return 0.0
        return tpr[idx[-1]]

    lr_sens  = sens_at_spec(y, lr_probs)
    rf_sens  = sens_at_spec(y, rf_probs)
    n2_sens  = sens_at_spec(y, news2)

    result = {
        "hours_before":   hours_before,
        "n_arrests":      y.sum(),
        "n_controls":     (y==0).sum(),
        "lr_auroc":       round(lr_auc, 3),
        "rf_auroc":       round(rf_auc, 3),
        "news2_auroc":    round(n2_auc, 3),
        "lr_sens_80spec": round(lr_sens, 3),
        "rf_sens_80spec": round(rf_sens, 3),
        "n2_sens_80spec": round(n2_sens, 3),
        "lr_probs":       lr_probs,
        "rf_probs":       rf_probs,
        "news2_scores":   news2,
        "y":              y,
    }

    print(f"\n  {hours_before}h before arrest:")
    print(f"    n_arrests={y.sum()}, n_controls={(y==0).sum()}")
    print(f"    AUROC  — LR: {lr_auc:.3f} | RF: {rf_auc:.3f} | NEWS2: {n2_auc:.3f}")
    print(f"    Sens@80%spec — LR: {lr_sens:.3f} | RF: {rf_sens:.3f} | NEWS2: {n2_sens:.3f}")

    return result


# ── figures ────────────────────────────────────────────────────────────────────

def generate_figures(results: list, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    BG     = "#0f0f1a"
    PURPLE = "#8b7cf8"
    TEAL   = "#5dcaa5"
    AMBER  = "#f0a05a"
    PINK   = "#e879a0"
    WHITE  = "#e0d8ff"
    MUTED  = "#3a3a50"

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG,
        "axes.edgecolor": "#2a2a3e", "axes.labelcolor": "#c4b8ff",
        "xtick.color": "#8a80b0", "ytick.color": "#8a80b0",
        "text.color": WHITE, "grid.color": "#1e1e30",
        "grid.linewidth": 0.5, "font.family": "monospace",
        "figure.dpi": 130,
    })

    valid = [r for r in results if r is not None]
    if not valid:
        print("No valid results to plot.")
        return

    # Figure 1: AUROC comparison across time windows
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Cardiac Arrest Early Warning — MIMIC-IV\nAUROC vs NEWS2 Baseline",
                 color=WHITE, fontsize=12)

    hours = [r["hours_before"] for r in valid]
    lr_aucs  = [r["lr_auroc"]    for r in valid]
    rf_aucs  = [r["rf_auroc"]    for r in valid]
    n2_aucs  = [r["news2_auroc"] for r in valid]

    ax = axes[0]
    x = np.arange(len(hours))
    w = 0.25
    ax.bar(x - w, lr_aucs,  w, color=PURPLE, alpha=0.8, label="Logistic Regression")
    ax.bar(x,     rf_aucs,  w, color=TEAL,   alpha=0.8, label="Random Forest")
    ax.bar(x + w, n2_aucs,  w, color=MUTED,  alpha=0.8, label="NEWS2 (baseline)")
    ax.axhline(0.5, color="white", lw=0.5, ls="--", alpha=0.3, label="Random")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}h before" for h in hours], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=9)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("AUROC by detection window", fontsize=9, color="#c4b8ff")
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2, axis="y")

    # Figure 2: Sensitivity @ 80% specificity
    ax = axes[1]
    lr_sens  = [r["lr_sens_80spec"] for r in valid]
    rf_sens  = [r["rf_sens_80spec"] for r in valid]
    n2_sens  = [r["n2_sens_80spec"] for r in valid]
    ax.bar(x - w, lr_sens,  w, color=PURPLE, alpha=0.8, label="Logistic Regression")
    ax.bar(x,     rf_sens,  w, color=TEAL,   alpha=0.8, label="Random Forest")
    ax.bar(x + w, n2_sens,  w, color=MUTED,  alpha=0.8, label="NEWS2 (baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}h before" for h in hours], fontsize=9)
    ax.set_ylabel("Sensitivity @ 80% specificity", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_title("Sensitivity at fixed specificity", fontsize=9, color="#c4b8ff")
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    out = output_dir / "fig1_auroc_comparison.png"
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  fig1 saved: {out}")

    # Figure 2: ROC curves for best window (6h)
    best = valid[-1]  # 6h window
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle(f"ROC Curves — {best['hours_before']}h Before Cardiac Arrest",
                 color=WHITE, fontsize=11)

    for probs, label, color in [
        (best["rf_probs"],    f"Random Forest (AUC={best['rf_auroc']:.3f})",  TEAL),
        (best["lr_probs"],    f"Logistic Reg  (AUC={best['lr_auroc']:.3f})",  PURPLE),
        (best["news2_scores"],f"NEWS2         (AUC={best['news2_auroc']:.3f})", MUTED),
    ]:
        fpr, tpr, _ = roc_curve(best["y"], probs)
        ax.plot(fpr, tpr, color=color, lw=1.5, label=label)

    ax.plot([0,1],[0,1], "w--", lw=0.5, alpha=0.3)
    ax.axvline(0.2, color=AMBER, lw=0.8, ls=":", alpha=0.6, label="80% specificity")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9)
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2)
    ax.set_title(f"n_arrests={best['n_arrests']}, n_controls={best['n_controls']}",
                 fontsize=8, color="#8a80b0")

    plt.tight_layout()
    out = output_dir / "fig2_roc_curves.png"
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  fig2 saved: {out}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Cardiac arrest early warning — MIMIC-IV pipeline"
    )
    parser.add_argument("--mimic_dir", type=Path, required=True,
                        help="Path to MIMIC-IV root directory")
    parser.add_argument("--output_dir", type=Path, default=Path("./cardiac_output"),
                        help="Output directory for figures and results")
    parser.add_argument("--hours", nargs="+", type=int, default=[1, 2, 4, 6],
                        help="Detection windows in hours before arrest")
    parser.add_argument("--max_stays", type=int, default=None,
                        help="Limit ICU stays for faster testing (e.g. 1000)")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("Cardiac Arrest Early Warning System — MIMIC-IV")
    print("A. Soledad Rosario · github.com/xtroubleclef")
    print("="*60)

    # Load data
    admissions, patients, icustays, diagnoses, arrest_hadm, charts = \
        load_mimic(args.mimic_dir)

    # Optionally subset for speed
    if args.max_stays:
        icustays = icustays.head(args.max_stays)
        charts = charts[charts["stay_id"].isin(icustays["stay_id"])]
        print(f"Subsetting to {args.max_stays} ICU stays for testing")

    # Build vitals wide
    print("\nBuilding hourly vitals matrix...")
    vitals_wide = build_vitals_wide(charts)
    print(f"  Vitals matrix: {len(vitals_wide):,} stay-hours")

    # Identify arrest events with timing
    # Use in-hospital death + arrest ICD as proxy for arrest time
    arrest_stays = icustays[icustays["hadm_id"].isin(arrest_hadm)].copy()
    arrest_stays = arrest_stays.merge(
        admissions[["hadm_id","deathtime","hospital_expire_flag"]], on="hadm_id"
    )
    # Use death time as arrest proxy (conservative — actual arrest slightly before)
    arrest_stays = arrest_stays.dropna(subset=["deathtime"])
    arrest_stays["arrest_time"] = arrest_stays["deathtime"]
    print(f"\nArrest events with timing: {len(arrest_stays):,}")

    # Build feature windows
    print("\nBuilding feature windows...")
    df = build_windows(vitals_wide, arrest_stays[["stay_id","arrest_time"]],
                       hours_before=args.hours)
    print(f"  Dataset: {len(df):,} rows, {df['label'].sum():,} pre-arrest, "
          f"{(df['label']==0).sum():,} controls")

    # Save dataset
    df.drop(columns=["lr_probs","rf_probs","news2_scores","y"],
            errors="ignore").to_csv(
        args.output_dir / "feature_dataset.csv", index=False
    )

    # Train and evaluate
    print("\nTraining models and evaluating vs NEWS2...")
    results = []
    for h in args.hours:
        r = train_and_evaluate(df, hours_before=h)
        results.append(r)

    # Summary table
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"{'Window':<10} {'LR AUROC':>10} {'RF AUROC':>10} "
          f"{'NEWS2':>8} {'LR Sens':>9} {'RF Sens':>9} {'N2 Sens':>9}")
    print("-"*60)
    for r in results:
        if r:
            print(f"{r['hours_before']}h before  "
                  f"{r['lr_auroc']:>10.3f} {r['rf_auroc']:>10.3f} "
                  f"{r['news2_auroc']:>8.3f} {r['lr_sens_80spec']:>9.3f} "
                  f"{r['rf_sens_80spec']:>9.3f} {r['n2_sens_80spec']:>9.3f}")

    # Figures
    print("\nGenerating figures...")
    generate_figures(results, args.output_dir)

    print("\nDone. Files saved to:", args.output_dir)
    print("\nKey pitch metric:")
    best_rf = max([r for r in results if r], key=lambda x: x["rf_auroc"])
    print(f"  Best RF AUROC: {best_rf['rf_auroc']:.3f} at "
          f"{best_rf['hours_before']}h before arrest")
    print(f"  NEWS2 AUROC:   {best_rf['news2_auroc']:.3f} at same window")
    print(f"  Improvement:   +{best_rf['rf_auroc']-best_rf['news2_auroc']:.3f} AUROC")


if __name__ == "__main__":
    main()
