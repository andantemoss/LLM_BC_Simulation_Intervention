##############################
# Note: We compute on individual profile agents as that is the only way we can 
# compare the stratified wasserstein distance for each subgroup since we have the ground truth
##############################

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf


def fmt_p(p):
    return np.nan if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")

def normalize_option(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s.lower()
    
# Load & combine llm data
all_dfs = []

for i in range(2):
    df = pd.read_csv(f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/200_Agents_EXP2_google_gemma-4-e4b_RUN{i}_indiv/Experiment2_Post-Intervention_user_responses.csv")
    df["run_id"] = f"{i}"
    df["model"] = "Gemma"
    all_dfs.append(df)

for i in range(2):
    df = pd.read_csv(f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/200_Agents_EXP2_qwen3.5-9b-mlx_RUN{i}_indiv/Experiment2_Post-Intervention_user_responses.csv")
    df["run_id"] = f"{i}"
    df["model"] = "Qwen"
    all_dfs.append(df)

combined_df = pd.concat(all_dfs, ignore_index=True)


# Merge with actual individual-level responses
actual_responses = pd.read_csv("Individual_Data.csv")

indiv_df = pd.merge(combined_df, actual_responses, how="left", left_on="_study_id", right_on="study_id")
qkm = pd.read_csv("01_MODEL_INPUTS/Question_DataFrame_Column_Map.csv")
mapping_dict = dict(zip(qkm["Question"], qkm["Key"]))
indiv_df["true_response"] = indiv_df.apply(lambda r: r.get(mapping_dict.get(r["question"])), axis=1)

# Age groups
indiv_df["Age_Group"] = pd.cut(
    indiv_df["Age"], bins=[35, 40, 45, 50, 55, 60], right=False,
    labels=["35–39", "40–44", "45–49", "50–54", "55–59"], include_lowest=True
)
# Housing groups
indiv_df["Housing_Group"] = indiv_df["_housing_type"].replace({
    "HDB or other Govt 1-3 room flat (including shop-house)": "HDB 1-4 Room Flats",
    "HDB 4-room flat": "HDB 1-4 Room Flats",
    "HDB 5-room flat": "HDB Executive or 5 Room flat",
    "HDB Executive": "HDB Executive or 5 Room flat",
    "Private/HUDC Apartment or Condominium": "Private Property or Other",
    "Terrace/Semi-detached/Bungalow": "Private Property or Other",
    "Others": "Private Property or Other"
})


print("\nHousing distribution:")
print(indiv_df["Housing_Group"].value_counts())

print("\nEmployment distribution:")
print(indiv_df["_employment"].value_counts())


# Load question options
question_options = pd.read_csv("01_MODEL_INPUTS/post_intervention_qns.csv")
indiv_df = indiv_df.merge(question_options, how="left", on="question")

# Calculate normalized Wasserstein distance
results = []
demographic_cols = ["_ethnic", "Age_Group", "Housing_Group", "_marital_status", "_employment"]

for demo_col in demographic_cols:
    for (run_id, group_val, question), group in indiv_df.groupby(["run_id", demo_col, "question"]):
        options = [normalize_option(x) for x in str(group["options"].iloc[0]).split(",")]
        gt_counts = np.array([float(x) for x in str(group["ground_truth_counts"].iloc[0]).split(",")])

        if gt_counts.sum() == 0:
            continue

        gt = gt_counts / gt_counts.sum()
        pred_counts = group["answer"].map(normalize_option).value_counts().reindex(options, fill_value=0)

        if pred_counts.sum() == 0: continue

        pred = pred_counts.values.astype(float)
        pred /= pred.sum()

        # get ordinal positions
        positions = np.arange(len(options))

        # calc wasserstein distance
        wd = wasserstein_distance(positions, positions, u_weights=gt, v_weights=pred)

        if len(options) > 1:  # normalize to get NWD
            wd /= (len(options) - 1)

        results.append({
            "run_id": run_id,
            "demographic_type": demo_col,
            "demographic_val": group_val,
            "question": question,
            "wasserstein": wd,
            "n_unique_profiles": group["_study_id"].nunique(),
            "n": len(group)
        })


results_df = pd.DataFrame(results)

print("\n==============================")
print("SUBGROUP NWD RESULTS")
print("==============================")

print(results_df)

results_df.to_csv(
    "demographic_subgrp_errors.csv",
    index=False
)


## linear mixed effect model
model_results = {}
posthoc_results = [] # post hoc bolm ferrorni
reference_terms = {}

for demo, sub in results_df.groupby("demographic_type"):
    sub = sub.dropna(subset=["wasserstein", "question", "demographic_val"]).copy()
    sub["demographic_val"] = sub["demographic_val"].astype(str)

    # Pick reference category
    unique_vals = sorted(sub["demographic_val"].unique())

    # ensure that "Yes" , or "Hdb 1-4 room flats" is at the front of the list to be the reference category
    ref = "Yes" if demo == "_employment" and "Yes" in unique_vals else \
          ("HDB 1-4 Room Flats" if demo == "Housing_Group" and "HDB 1-4 Room Flats" in unique_vals else unique_vals[0])
    
    reference_terms[demo] = ref
    categories = [ref] + [v for v in unique_vals if v != ref]
    sub["demographic_val"] = pd.Categorical(sub["demographic_val"], categories=categories, ordered=False)

    # Fit LME model
    result = smf.mixedlm("wasserstein ~ C(demographic_val)", data=sub, groups=sub["question"], vc_formula={"run": "0 + C(run_id)"}).fit()
    model_results[demo] = result

    conf_intervals = result.conf_int()
    for term in [t for t in result.fe_params.index if t != "Intercept"]:
        posthoc_results.append({
            "Demographic": demo, "Term": term, "Estimate": result.fe_params[term],
            "CI_lower": conf_intervals.loc[term, 0], "CI_upper": conf_intervals.loc[term, 1],
            "p_value_raw_numeric": result.pvalues[term]
        })

# holm correction across all results
posthoc_df = pd.DataFrame(posthoc_results)
reject, adjusted_p, _, _ = multipletests(posthoc_df["p_value_raw_numeric"], alpha=0.05, method="holm")

posthoc_df["p_value_Holm_numeric"] = adjusted_p
posthoc_df["Significant_Holm"] = reject
posthoc_df["p_value_raw"] = posthoc_df["p_value_raw_numeric"].apply(fmt_p)
posthoc_df["p_value_Holm"] = posthoc_df["p_value_Holm_numeric"].apply(fmt_p)

print("\n==========================================")
print("HOLM-CORRECTED POST-HOC RESULTS")
print("==========================================")

print(posthoc_df[["Demographic", "Term", "Estimate", "CI_lower", "CI_upper", "p_value_raw", "p_value_Holm", "Significant_Holm"]].to_string(index=False))
posthoc_df.to_csv(
    "demographic_posthoc_holm.csv",
    index=False
)

# Aggregate mean NWD and sample size

subgroup_stats = results_df.groupby(["demographic_type", "demographic_val"]).agg(
    Mean_Wasserstein=("wasserstein", "mean"), Std_Wasserstein=("wasserstein", "std"),
    Min_n=("n", "min"), Max_n=("n", "max")
).reset_index().rename(columns={"demographic_type": "Demographic", "demographic_val": "Term"})

subgroup_stats["n_per_run"] = subgroup_stats["Min_n"].astype(int).astype(str) + "–" + subgroup_stats["Max_n"].astype(int).astype(str)
subgroup_stats["Term_formatted"] = subgroup_stats.apply(
    lambda r: "Intercept" if r["Term"] == reference_terms.get(r["Demographic"]) else f"C(demographic_val)[T.{r['Term']}]", axis=1
)

ref_rows = subgroup_stats[subgroup_stats.apply(lambda r: r["Term"] == reference_terms.get(r["Demographic"]), axis=1)].copy()
ref_rows["Term"] = "Intercept"
for col in ["Estimate", "CI_lower", "CI_upper", "p_value_raw", "p_value_Holm", "Significant_Holm"]:
    ref_rows[col] = np.nan

# Merge and Format Final Summary Table
summary_table = pd.merge(
    posthoc_df[["Demographic", "Term", "Estimate", "CI_lower", "CI_upper", "p_value_raw", "p_value_Holm", "Significant_Holm"]],
    subgroup_stats[["Demographic", "Term_formatted", "Mean_Wasserstein", "Std_Wasserstein", "n_per_run"]],
    left_on=["Demographic", "Term"], right_on=["Demographic", "Term_formatted"], how="left"
).drop(columns=["Term_formatted"])

summary_table = pd.concat([summary_table, ref_rows], ignore_index=True)
summary_table["NWD"] = summary_table["Mean_Wasserstein"].map("{:.3f}".format) + " (" + summary_table["Std_Wasserstein"].map("{:.3f}".format) + ")"

summary_table["Coefficient Estimate (95% CI)"] = summary_table.apply(
    lambda r: f"{r['Estimate']:.2f} ({r['CI_lower']:.2f} to {r['CI_upper']:.2f})" if pd.notna(r["Estimate"]) else np.nan, axis=1
)

final_cols = ["Demographic", "Term", "NWD", "Coefficient Estimate (95% CI)", "p_value_raw", "p_value_Holm", "Significant_Holm", "n_per_run"]
summary_table = summary_table[final_cols]

print("\n==========================================")
print("FINAL DEMOGRAPHIC ANALYSIS TABLE")
print("==========================================")
print(summary_table.to_string(index=False))