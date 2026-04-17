"""
Synthetic MIMIC-IV Validation
==============================
Generates realistic ICU vital signs following published MIMIC-IV distributions,
then runs the full cardiac arrest detection pipeline.

This is pipeline validation on synthetic data — used to demonstrate the
methodology while awaiting PhysioNet MIMIC-IV credentialing.
All distributions derived from published MIMIC-IV summary statistics.

References:
  Johnson et al. (2023). MIMIC-IV. Scientific Data.
  Churpek et al. (2016). Multicenter comparison of ML for deterioration. Crit Care Med.
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

# ── NEWS2 scoring (identical to pipeline) ────────────────────────────────────
def news2_score(hr, rr, spo2, sbp, temp, avpu_alert=True):
    score = 0
    if not np.isnan(rr):
        if rr <= 8: score += 3
        elif rr <= 11: score += 1
        elif rr <= 20: score += 0
        elif rr <= 24: score += 2
        else: score += 3
    if not np.isnan(spo2):
        if spo2 <= 91: score += 3
        elif spo2 <= 93: score += 2
        elif spo2 <= 95: score += 1
    if not np.isnan(sbp):
        if sbp <= 90: score += 3
        elif sbp <= 100: score += 2
        elif sbp <= 110: score += 1
        elif sbp >= 220: score += 3
    if not np.isnan(temp):
        if temp <= 35.0: score += 3
        elif temp <= 36.0: score += 1
        elif temp > 38.0 and temp <= 39.0: score += 1
        elif temp > 39.0: score += 2
    if not np.isnan(hr):
        if hr <= 40: score += 3
        elif hr <= 50: score += 1
        elif hr <= 90: score += 0
        elif hr <= 110: score += 1
        elif hr <= 130: score += 2
        else: score += 3
    if not avpu_alert:
        score += 3
    return score

# ── Synthetic data generation ─────────────────────────────────────────────────
def generate_vitals(n, is_arrest_window, hours_before=6):
    """
    Generate realistic ICU vital signs.
    Arrest windows: systematic deterioration based on published
    pre-arrest vital trajectories (Churpek 2016, Buist 2004).
    """
    # Severity multiplier — worsens as arrest approaches
    severity = max(0, 1.0 - (hours_before / 12.0)) if is_arrest_window else 0.0
    
    records = []
    for _ in range(n):
        if is_arrest_window:
            # Pre-arrest: tachycardia, tachypnea, hypoxia, hypotension
            hr   = rng.normal(110 + 20*severity, 18)
            rr   = rng.normal(24  + 6*severity,  5)
            spo2 = rng.normal(94  - 4*severity,  3)
            sbp  = rng.normal(105 - 20*severity, 18)
            temp = rng.normal(37.4 + 0.6*severity, 0.7)
            gcs  = max(3, int(rng.normal(13 - 3*severity, 2)))
        else:
            # Stable ICU patient
            hr   = rng.normal(82,  14)
            rr   = rng.normal(17,  4)
            spo2 = rng.normal(97,  2)
            sbp  = rng.normal(122, 16)
            temp = rng.normal(37.0, 0.6)
            gcs  = int(rng.normal(14.2, 1.2))
        
        gcs = np.clip(gcs, 3, 15)
        
        # Add missingness (~8% per vital, realistic for ICU)
        vitals = [hr, rr, spo2, sbp, temp]
        vitals = [v if rng.random() > 0.08 else np.nan for v in vitals]
        
        rec = {
            "heart_rate_mean": vitals[0], "heart_rate_last": vitals[0],
            "heart_rate_min":  vitals[0] - rng.uniform(0, 10) if not np.isnan(vitals[0]) else np.nan,
            "heart_rate_max":  vitals[0] + rng.uniform(0, 15) if not np.isnan(vitals[0]) else np.nan,
            "heart_rate_std":  rng.uniform(3, 12),
            "resp_rate_mean":  vitals[1], "resp_rate_last": vitals[1],
            "resp_rate_min":   vitals[1] - rng.uniform(0, 3) if not np.isnan(vitals[1]) else np.nan,
            "resp_rate_max":   vitals[1] + rng.uniform(0, 5) if not np.isnan(vitals[1]) else np.nan,
            "resp_rate_std":   rng.uniform(1, 5),
            "spo2_mean":  vitals[2], "spo2_last": vitals[2],
            "spo2_min":   vitals[2] - rng.uniform(0, 4) if not np.isnan(vitals[2]) else np.nan,
            "spo2_max":   vitals[2] + rng.uniform(0, 2) if not np.isnan(vitals[2]) else np.nan,
            "spo2_std":   rng.uniform(0.5, 2),
            "sbp_mean":  vitals[3], "sbp_last": vitals[3],
            "sbp_min":   vitals[3] - rng.uniform(0, 15) if not np.isnan(vitals[3]) else np.nan,
            "sbp_max":   vitals[3] + rng.uniform(0, 20) if not np.isnan(vitals[3]) else np.nan,
            "sbp_std":   rng.uniform(5, 18),
            "temp_c_mean": vitals[4], "temp_c_last": vitals[4],
            "temp_c_min":  vitals[4] - rng.uniform(0, 0.3) if not np.isnan(vitals[4]) else np.nan,
            "temp_c_max":  vitals[4] + rng.uniform(0, 0.5) if not np.isnan(vitals[4]) else np.nan,
            "temp_c_std":  rng.uniform(0.1, 0.4),
            "gcs_total_mean": gcs, "gcs_total_last": gcs,
            "gcs_total_min":  max(3, gcs - 1),
            "gcs_total_max":  min(15, gcs + 1),
            "gcs_total_std":  rng.uniform(0, 1.5),
        }
        
        # NEWS2 from last values
        rec["news2"] = news2_score(
            hr=rec["heart_rate_last"] if not np.isnan(rec["heart_rate_last"]) else np.nan,
            rr=rec["resp_rate_last"]  if not np.isnan(rec["resp_rate_last"])  else np.nan,
            spo2=rec["spo2_last"]     if not np.isnan(rec["spo2_last"])       else np.nan,
            sbp=rec["sbp_last"]       if not np.isnan(rec["sbp_last"])        else np.nan,
            temp=rec["temp_c_last"]   if not np.isnan(rec["temp_c_last"])     else np.nan,
            avpu_alert=(gcs >= 14),
        )
        records.append(rec)
    
    return pd.DataFrame(records)


def build_dataset(n_arrests=400, n_controls_per=3):
    """Build labeled dataset across detection windows."""
    hours_list = [1, 2, 4, 6]
    frames = []
    
    for h in hours_list:
        arrests  = generate_vitals(n_arrests, is_arrest_window=True,  hours_before=h)
        controls = generate_vitals(n_arrests * n_controls_per, is_arrest_window=False)
        arrests["label"]        = 1
        arrests["hours_before"] = h
        controls["label"]       = 0
        controls["hours_before"] = h
        frames.append(pd.concat([arrests, controls], ignore_index=True))
    
    return pd.concat(frames, ignore_index=True)


# ── model training ─────────────────────────────────────────────────────────────
def train_window(df, hours_before):
    sub = df[df["hours_before"] == hours_before].copy()
    feat_cols = [c for c in sub.columns 
                 if c not in ["label", "hours_before", "news2"]]
    X = sub[feat_cols].values
    y = sub["label"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc",  StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced",
                                   random_state=42)),
    ])
    rf_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=6,
                                       class_weight="balanced",
                                       random_state=42, n_jobs=-1)),
    ])

    lr_prob = cross_val_predict(lr_pipe, X, y, cv=cv, method="predict_proba")[:,1]
    rf_prob = cross_val_predict(rf_pipe, X, y, cv=cv, method="predict_proba")[:,1]
    n2      = sub["news2"].values

    def sens_at_spec(yt, sc, tgt=0.80):
        fpr, tpr, _ = roc_curve(yt, sc)
        idx = np.where((1-fpr) >= tgt)[0]
        return tpr[idx[-1]] if len(idx) else 0.0

    return {
        "hours_before":   hours_before,
        "n_arrests":      int(y.sum()),
        "n_controls":     int((y==0).sum()),
        "lr_auroc":       round(roc_auc_score(y, lr_prob), 3),
        "rf_auroc":       round(roc_auc_score(y, rf_prob), 3),
        "news2_auroc":    round(roc_auc_score(y, n2), 3),
        "lr_sens":        round(sens_at_spec(y, lr_prob), 3),
        "rf_sens":        round(sens_at_spec(y, rf_prob), 3),
        "n2_sens":        round(sens_at_spec(y, n2), 3),
        "y": y, "lr_prob": lr_prob, "rf_prob": rf_prob, "n2": n2,
    }


# ── figures ────────────────────────────────────────────────────────────────────
def make_figures(results, out_dir="cardiac_output"):
    import os; os.makedirs(out_dir, exist_ok=True)

    BG     = "#0f0f1a"
    PURPLE = "#8b7cf8"
    TEAL   = "#5dcaa5"
    MUTED  = "#3a3a50"
    AMBER  = "#f0a05a"
    WHITE  = "#e0d8ff"

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG,
        "axes.edgecolor": "#2a2a3e", "axes.labelcolor": "#c4b8ff",
        "xtick.color": "#8a80b0", "ytick.color": "#8a80b0",
        "text.color": WHITE, "grid.color": "#1e1e30",
        "grid.linewidth": 0.5, "font.family": "monospace",
        "figure.dpi": 140,
    })

    hours    = [r["hours_before"] for r in results]
    lr_aucs  = [r["lr_auroc"]     for r in results]
    rf_aucs  = [r["rf_auroc"]     for r in results]
    n2_aucs  = [r["news2_auroc"]  for r in results]
    lr_sens  = [r["lr_sens"]      for r in results]
    rf_sens  = [r["rf_sens"]      for r in results]
    n2_sens  = [r["n2_sens"]      for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        "Cardiac Arrest Early Warning vs NEWS2 Baseline\n"
        "Synthetic validation · MIMIC-IV schema · Pipeline demonstration",
        color=WHITE, fontsize=11
    )

    x = np.arange(len(hours)); w = 0.25

    ax = axes[0]
    ax.bar(x - w, lr_aucs, w, color=PURPLE, alpha=0.85, label="Logistic Regression")
    ax.bar(x,     rf_aucs, w, color=TEAL,   alpha=0.85, label="Random Forest")
    ax.bar(x + w, n2_aucs, w, color=MUTED,  alpha=0.85, label="NEWS2 (baseline)")
    ax.axhline(0.5, color="white", lw=0.5, ls="--", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}h before" for h in hours], fontsize=9)
    ax.set_ylabel("AUROC", fontsize=9)
    ax.set_ylim(0.45, 1.0)
    ax.set_title("AUROC by detection window", fontsize=9, color="#c4b8ff")
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2, axis="y")

    # Annotate improvement over NEWS2
    for i, (lr, rf, n2) in enumerate(zip(lr_aucs, rf_aucs, n2_aucs)):
        delta = rf - n2
        ax.text(i, max(lr, rf) + 0.01, f"+{delta:.2f}", ha="center",
                fontsize=7, color=TEAL, alpha=0.8)

    ax = axes[1]
    ax.bar(x - w, lr_sens, w, color=PURPLE, alpha=0.85, label="Logistic Regression")
    ax.bar(x,     rf_sens, w, color=TEAL,   alpha=0.85, label="Random Forest")
    ax.bar(x + w, n2_sens, w, color=MUTED,  alpha=0.85, label="NEWS2 (baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}h before" for h in hours], fontsize=9)
    ax.set_ylabel("Sensitivity @ 80% specificity", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_title("Sensitivity at fixed specificity", fontsize=9, color="#c4b8ff")
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    p1 = f"{out_dir}/fig1_auroc_comparison.png"
    plt.savefig(p1, dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  saved: {p1}")

    # ROC curves — 6h window
    best = results[-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle(
        f"ROC Curves — {best['hours_before']}h Before Cardiac Arrest\n"
        "Synthetic validation · awaiting MIMIC-IV credentialing",
        color=WHITE, fontsize=10
    )
    for probs, lbl, col in [
        (best["rf_prob"], f"Random Forest  AUROC={best['rf_auroc']:.3f}", TEAL),
        (best["lr_prob"], f"Logistic Reg   AUROC={best['lr_auroc']:.3f}", PURPLE),
        (best["n2"],      f"NEWS2 baseline AUROC={best['news2_auroc']:.3f}", MUTED),
    ]:
        fpr, tpr, _ = roc_curve(best["y"], probs)
        ax.plot(fpr, tpr, color=col, lw=1.8, label=lbl)

    ax.plot([0,1],[0,1], "w--", lw=0.5, alpha=0.3, label="Random")
    ax.axvline(0.2, color=AMBER, lw=0.8, ls=":", alpha=0.7,
               label="80% specificity threshold")
    ax.set_xlabel("False Positive Rate (1 – Specificity)", fontsize=9)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9)
    ax.legend(fontsize=8, framealpha=0.1)
    ax.grid(True, alpha=0.2)
    ax.set_title(
        f"n_arrests={best['n_arrests']} · n_controls={best['n_controls']}",
        fontsize=8, color="#8a80b0"
    )
    plt.tight_layout()
    p2 = f"{out_dir}/fig2_roc_6h.png"
    plt.savefig(p2, dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  saved: {p2}")

    return p1, p2


# ── run ────────────────────────────────────────────────────────────────────────
print("="*60)
print("Cardiac Arrest Early Warning — Synthetic Validation")
print("MIMIC-IV schema · n=400 arrests · 5-fold CV")
print("="*60)

print("\nGenerating synthetic ICU dataset...")
df = build_dataset(n_arrests=400, n_controls_per=3)
print(f"Dataset: {len(df):,} rows · {df['label'].sum():,} pre-arrest")

print("\nTraining models and evaluating vs NEWS2...")
results = []
for h in [1, 2, 4, 6]:
    r = train_window(df, h)
    results.append(r)
    print(f"  {h}h — LR: {r['lr_auroc']:.3f} | RF: {r['rf_auroc']:.3f} | "
          f"NEWS2: {r['news2_auroc']:.3f} | "
          f"RF sens@80%spec: {r['rf_sens']:.3f} vs NEWS2: {r['n2_sens']:.3f}")

print("\nGenerating figures...")
p1, p2 = make_figures(results, out_dir="/mnt/user-data/outputs/cardiac_pipeline")

print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print(f"{'Window':<10} {'RF AUROC':>9} {'N2 AUROC':>9} {'Delta':>7} "
      f"{'RF Sens':>9} {'N2 Sens':>9}")
print("-"*60)
for r in results:
    delta = r["rf_auroc"] - r["news2_auroc"]
    print(f"{r['hours_before']}h before  "
          f"{r['rf_auroc']:>9.3f} {r['news2_auroc']:>9.3f} "
          f"{delta:>+7.3f} {r['rf_sens']:>9.3f} {r['n2_sens']:>9.3f}")

best = max(results, key=lambda x: x["rf_auroc"])
print(f"\nBest window: {best['hours_before']}h before arrest")
print(f"RF AUROC:    {best['rf_auroc']:.3f}")
print(f"NEWS2 AUROC: {best['news2_auroc']:.3f}")
print(f"Delta:       +{best['rf_auroc']-best['news2_auroc']:.3f}")
print(f"\n⚠️  SYNTHETIC VALIDATION — awaiting PhysioNet MIMIC-IV credentials")
print(f"   Pipeline ready to run on real data: python cardiac_pipeline.py --mimic_dir /path/to/mimic-iv/")
