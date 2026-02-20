"""
mixed_model_autopipeline.py

Auto-generates:
1) LMM fixed effects (Trial vs BL) + FDR correction
2) Estimated marginal means (EMMs) per Trial + 95% CI + plots with CI bars
3) Pairwise Trial contrasts (including your requested pairs) + 95% CI + FDR correction

Model: Outcome ~ Trial + (1 | Participant)
BL is the reference trial (so Trial[T.L1] etc are differences vs BL).

Outputs saved to:
<your output_folder>/
  LMM_fixed_effects_with_FDR.csv
  LMM_emmeans_with_95CI.csv
  LMM_pairwise_contrasts_with_FDR.csv
  Plots/
    <Outcome>_EMM_95CI.png
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import patsy
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# =========================
# SETTINGS
# =========================
file_path = r"/Users/evanquan/Desktop/Lego Plug-in Gait Outputs/IC_summary_results.csv"
output_folder = r"/Users/evanquan/Desktop/Lego Plug-in Gait Outputs/LMM_Results"
os.makedirs(output_folder, exist_ok=True)
plots_folder = os.path.join(output_folder, "Plots")
os.makedirs(plots_folder, exist_ok=True)

# Choose outcomes to analyze
outcomes = [
    "LAnkleAnglesX", "LAnkleAnglesY", "LKneeAnglesX", "LHipAnglesX",
    "RAnkleAnglesX", "RAnkleAnglesY", "RKneeAnglesX", "RHipAnglesX",
    "LAnkleMomentX", "RAnkleMomentX",
]

# Trial ordering + reference
trial_order = ["BL", "L1", "L2", "LS", "LP"]

# Which pairwise contrasts to compute:
# - "requested" = just: L1/LS, L2/LS, L1/LP, L2/LP, LS/LP
# - "all" = all pairwise contrasts among BL, L1, L2, LS, LP
pairwise_mode = "requested"  # change to "all" if you want everything

requested_pairs = [("L1", "LS"), ("L2", "LS"), ("L1", "LP"), ("L2", "LP"), ("LS", "LP")]

# MixedLM fit settings
use_reml = True  # True is typical for inference on fixed effects in many contexts


# =========================
# HELPERS
# =========================
Z_95 = 1.959963984540054  # ~1.96

def norm_cdf(x: float) -> float:
    """Standard normal CDF without scipy."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def two_sided_p_from_z(z: float) -> float:
    return 2.0 * (1.0 - norm_cdf(abs(z)))

def compute_emm_and_ci(result, trial_levels):
    """
    Compute Estimated Marginal Means (EMMs) and 95% CIs for each trial using fixed effects only.
    Uses patsy design matrix consistent with the model.
    """
    fe_names = list(result.fe_params.index)
    fe = result.fe_params.values

    cov_all = result.cov_params()
    cov_fe = cov_all.loc[fe_names, fe_names].values

    design_info = result.model.data.design_info  # patsy encoding

    rows = []
    for trial in trial_levels:
        new = pd.DataFrame({"Trial": [trial]})
        X = patsy.build_design_matrices([design_info], new)[0]
        X = np.asarray(X)  # shape (1, k)

        mean = float((X @ fe).item())
        se = float(np.sqrt((X @ cov_fe @ X.T).item()))
        ci_low = mean - Z_95 * se
        ci_high = mean + Z_95 * se

        rows.append({
            "Trial": trial,
            "EMM": mean,
            "SE": se,
            "CI_low": ci_low,
            "CI_high": ci_high
        })

    return pd.DataFrame(rows)

def compute_pairwise_contrasts(result, trial_levels, outcome_name, mode="requested"):
    """
    Compute pairwise contrasts between trials using linear contrasts on fixed effects.
    Returns a DataFrame with estimate, SE, z, p, 95% CI.
    """
    fe_index = list(result.fe_params.index)
    fe = result.fe_params.values

    cov_all = result.cov_params()
    cov_fe = cov_all.loc[fe_index, fe_index].values

    # Build the design vector for each trial (fixed effects only) using patsy
    design_info = result.model.data.design_info

    def design_vec(trial):
        new = pd.DataFrame({"Trial": [trial]})
        X = patsy.build_design_matrices([design_info], new)[0]
        return np.asarray(X).reshape(-1)  # (k,)

    X_trial = {t: design_vec(t) for t in trial_levels}

    if mode == "requested":
        pairs = requested_pairs
    elif mode == "all":
        pairs = []
        for i in range(len(trial_levels)):
            for j in range(i + 1, len(trial_levels)):
                pairs.append((trial_levels[i], trial_levels[j]))
    else:
        raise ValueError("pairwise_mode must be 'requested' or 'all'")

    rows = []
    for a, b in pairs:
        if a not in X_trial or b not in X_trial:
            continue

        c = X_trial[a] - X_trial[b]  # contrast vector

        est = float(c @ fe)
        se = float(np.sqrt(c @ cov_fe @ c))
        z = est / se if se > 0 else np.nan
        p = two_sided_p_from_z(z) if np.isfinite(z) else np.nan
        ci_low = est - Z_95 * se
        ci_high = est + Z_95 * se

        rows.append({
            "Outcome": outcome_name,
            "Contrast": f"{a} - {b}",
            "Estimate": est,
            "SE": se,
            "z": z,
            "p": p,
            "CI_low": ci_low,
            "CI_high": ci_high
        })

    return pd.DataFrame(rows)

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


# =========================
# LOAD + FORMAT DATA
# =========================
df = pd.read_csv(file_path)

if "Participant" not in df.columns or "Trial" not in df.columns:
    raise ValueError("IC_summary_results.csv must contain 'Participant' and 'Trial' columns.")

df["Participant"] = df["Participant"].astype("category")
df["Trial"] = df["Trial"].astype("category")

# Enforce category order (BL reference)
df["Trial"] = df["Trial"].cat.set_categories(trial_order, ordered=True)

print("Trial counts:\n", df["Trial"].value_counts(dropna=False))


# =========================
# RUN PIPELINE
# =========================
fixed_rows = []
emmeans_rows = []
pairwise_rows = []

def save_lmm_diagnostic_plots(outcome, df_model, result, emm_df_plot, plots_folder):
    """
    Creates:
    1) Raw data scatter + EMMs w/ 95% CI
    2) Residuals vs fitted
    3) Q-Q plot of residuals
    """
    # ---------- 1) Raw + EMM ----------
    plt.figure()

    trials = emm_df_plot["Trial"].tolist()
    trial_to_x = {t: i for i, t in enumerate(trials)}

    x_raw = df_model["Trial"].map(trial_to_x).astype(float).to_numpy()
    jitter = np.random.uniform(-0.08, 0.08, size=len(x_raw))
    x_raw = x_raw + jitter

    plt.scatter(x_raw, df_model[outcome].to_numpy(), alpha=0.6)

    y = emm_df_plot["EMM"].to_numpy()
    yerr = (emm_df_plot["CI_high"].to_numpy() - emm_df_plot["CI_low"].to_numpy()) / 2.0
    x = np.arange(len(trials))
    plt.errorbar(x, y, yerr=yerr, fmt="o", capsize=4)

    plt.xticks(x, trials)
    plt.title(f"{outcome}: Raw data + LMM EMM (95% CI)")
    plt.xlabel("Trial")
    plt.ylabel(outcome)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, f"{outcome}_RAW_plus_EMM.png"))
    plt.close()

    # ---------- 2) Residuals vs fitted ----------
    fitted = np.asarray(result.fittedvalues)
    resid = np.asarray(result.resid)

    plt.figure()
    plt.scatter(fitted, resid, alpha=0.7)
    plt.axhline(0, linewidth=1)
    plt.title(f"{outcome}: Residuals vs Fitted")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, f"{outcome}_RESID_vs_FITTED.png"))
    plt.close()

    # ---------- 3) Q-Q plot ----------
    plt.figure()
    sm.qqplot(resid, line="45", fit=True)
    plt.title(f"{outcome}: Residual Q-Q Plot")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, f"{outcome}_QQplot.png"))
    plt.close()


def save_spaghetti_plot(outcome, df_model, emm_df_plot, plots_folder):
    """
    Spaghetti plot:
    - Each participant = one line across trials
    - Overlays LMM EMMs
    """
    plt.figure()

    trials = emm_df_plot["Trial"].tolist()
    trial_to_x = {t: i for i, t in enumerate(trials)}

    # One line per participant
    for pid, sub_df in df_model.groupby("Participant"):
        sub_df = sub_df.sort_values("Trial")
        x = sub_df["Trial"].map(trial_to_x).to_numpy()
        y = sub_df[outcome].to_numpy()
        plt.plot(x, y, alpha=0.4)

    # Overlay EMM
    x_emm = np.arange(len(trials))
    y_emm = emm_df_plot["EMM"].to_numpy()
    plt.plot(x_emm, y_emm, marker="o", linewidth=3)

    plt.xticks(x_emm, trials)
    plt.title(f"{outcome}: Participant trajectories + LMM mean")
    plt.xlabel("Trial")
    plt.ylabel(outcome)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, f"{outcome}_SPAGHETTI.png"))
    plt.close()

for outcome in outcomes:
    if outcome not in df.columns:
        print(f"Skipping {outcome}: not found in CSV.")
        continue

    df_model = df.dropna(subset=[outcome, "Participant", "Trial"]).copy()

    # Basic sanity checks
    if df_model["Participant"].nunique() < 3 or len(df_model) < 10:
        print(f"Skipping {outcome}: too few rows/participants.")
        continue

    # Ensure numeric outcome
    df_model[outcome] = pd.to_numeric(df_model[outcome], errors="coerce")
    df_model = df_model.dropna(subset=[outcome])

    if len(df_model) < 10:
        print(f"Skipping {outcome}: too few numeric rows after coercion.")
        continue

    print(f"\nFitting LMM: {outcome} (n={len(df_model)}, participants={df_model['Participant'].nunique()})")

    # Fit model
    try:
        model = smf.mixedlm(f"{outcome} ~ Trial", df_model, groups=df_model["Participant"])
        result = model.fit(reml=use_reml)
    except Exception as e:
        print(f"  Model failed for {outcome}: {e}")
        continue

    # -------------------------
    # FIXED EFFECTS (Trial vs BL) + p
    # -------------------------
    fe_names = list(result.fe_params.index)
    pvals = result.pvalues.loc[fe_names]

    # statsmodels MixedLM sometimes has bse_fe, but keep robust:
    bse_series = getattr(result, "bse_fe", None)
    if bse_series is None:
        # fall back to sqrt(diag(cov_params)) for fixed effects
        cov_all = result.cov_params().loc[fe_names, fe_names]
        bse_series = pd.Series(np.sqrt(np.diag(cov_all.values)), index=fe_names)

    for term in fe_names:
        fixed_rows.append({
            "Outcome": outcome,
            "Term": term,
            "Coef": safe_float(result.fe_params.loc[term]),
            "SE": safe_float(bse_series.loc[term]),
            "z": safe_float(result.tvalues.loc[term]) if hasattr(result, "tvalues") else np.nan,
            "p": safe_float(pvals.loc[term]),
        })

    # -------------------------
    # EMMs + 95% CI (for plots + table)
    # -------------------------
    trial_levels = [t for t in trial_order if t in df_model["Trial"].cat.categories]
    emm_df = compute_emm_and_ci(result, trial_levels)
    emm_df.insert(0, "Outcome", outcome)
    emmeans_rows.append(emm_df)

    emm_df_plot = emm_df.sort_values("Trial")
    # -------------------------
    # Pairwise contrasts (requested or all) + 95% CI
    # -------------------------
    pair_df = compute_pairwise_contrasts(result, trial_levels, outcome, mode=pairwise_mode)
    pairwise_rows.append(pair_df)

    save_lmm_diagnostic_plots(outcome, df_model, result, emm_df_plot, plots_folder)
    save_spaghetti_plot(outcome, df_model, emm_df_plot, plots_folder)

# =========================
# COMBINE TABLES
# =========================
fixed_df = pd.DataFrame(fixed_rows)
emmeans_df = pd.concat(emmeans_rows, ignore_index=True) if emmeans_rows else pd.DataFrame()
pairwise_df = pd.concat(pairwise_rows, ignore_index=True) if pairwise_rows else pd.DataFrame()

# =========================
# FDR CORRECTION
# =========================
# Fixed effects: FDR ONLY on Trial terms (exclude Intercept)
if not fixed_df.empty:
    trial_mask = fixed_df["Term"].str.startswith("Trial")
    pvals_trial = fixed_df.loc[trial_mask, "p"].to_numpy(dtype=float)

    fixed_df["p_FDR"] = np.nan
    if np.isfinite(pvals_trial).any():
        _, p_fdr, _, _ = multipletests(pvals_trial, method="fdr_bh")
        fixed_df.loc[trial_mask, "p_FDR"] = p_fdr

# Pairwise contrasts: FDR across all contrasts (all outcomes)
if not pairwise_df.empty:
    pvals_pairs = pairwise_df["p"].to_numpy(dtype=float)
    pairwise_df["p_FDR"] = np.nan
    if np.isfinite(pvals_pairs).any():
        _, p_fdr_pairs, _, _ = multipletests(pvals_pairs, method="fdr_bh")
        pairwise_df["p_FDR"] = p_fdr_pairs

# =========================
# SAVE OUTPUTS
# =========================
fixed_out = os.path.join(output_folder, "LMM_fixed_effects_with_FDR.csv")
emm_out = os.path.join(output_folder, "LMM_emmeans_with_95CI.csv")
pair_out = os.path.join(output_folder, "LMM_pairwise_contrasts_with_FDR.csv")

fixed_df.to_csv(fixed_out, index=False)
emmeans_df.to_csv(emm_out, index=False)
pairwise_df.to_csv(pair_out, index=False)

print("\nDONE ✅")
print("Saved fixed effects:", fixed_out)
print("Saved EMMs + CI:", emm_out)
print("Saved pairwise contrasts:", pair_out)
print("Saved plots to:", plots_folder)
print("\nPairwise mode:", pairwise_mode)
