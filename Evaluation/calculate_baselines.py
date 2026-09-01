import numpy as np
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
import pandas as pd
import pprint

rng = np.random.default_rng(0)
n_agents = 50
n_trials = 5

# split_ratio represents the fraction for the first subset 
split_ratio = 0.5

#####################################
# Calculate the Random Baselines
####################################

## Calculate Baseline for Experiment 1
rows: list[tuple[str, int, list[int]]] = [
("What do you think is your chance of getting breast cancer",7,[791,641,555,2113,319,77,22]),
("Not much can be done to lower risk",7,[646,699,836,1272,547,274,244]),
("Not much can be done to lower dying risk",7,[902,926,843,1192,385,187,173]),
("Family history → will not get cancer",2,[627,3891]),
("Young → will not get cancer",2,[165,4353]),
("Young → no screening needed",2,[164,4354]),
("Gave birth → will not get cancer",2,[95,4423]),
("Breastfed → will not get cancer",2,[132,4386]),
("Healthy lifestyle prevents cancer",2,[2089,2429]),
("Early detection improves survival",2,[4381,137]),
("Screening is embarrassing",2,[638,3880]),
("Screening is expensive",2,[1823,2695]),
("Mammogram causes cancer",2,[675,3843]),
("Willingness to screen",2,[287,4231])
]

def tvd(p, q) -> float:
    return 0.5 * np.sum(np.abs(np.array(p) - np.array(q)))

tvd_runs = []
js_runs = []

for _ in range(n_trials):
    tvd_questions = []
    js_questions = []

    for name, k, counts in rows:
        counts = np.array(counts)
        actual_rand_probs = counts / counts.sum()

        sampled_counts = np.random.multinomial(n_agents, np.ones(k) / k)
        rand_sample = sampled_counts / n_agents

        js_questions.append(jensenshannon(actual_rand_probs, rand_sample, base=2))
        tvd_questions.append(tvd(actual_rand_probs, rand_sample))

    tvd_runs.append(np.mean(tvd_questions))
    js_runs.append(np.mean(js_questions))

print("#" * 50)
print("Experiment 1 (Random Baseline)")
print("#" * 50)
print(f"TVD: {np.mean(tvd_runs):.4f} ± {np.std(tvd_runs):.4f}")
print(f"Jensen Shannon Dist: {np.mean(js_runs):.4f} ± {np.std(js_runs):.4f}")
print("\n\n")




## Calculate Baseline for Experiment 2
rows_exp2 = [
    ("How would you rate your overall health during the past week? ", [17,51,136,1106,809,1639,367], 7),
    ("How would you rate your overall quality of life during the past week? ", [9,37,110,1033,866,1716,354], 7),
    ("I have a clear understanding of my breast cancer risk classification from my report.", [1355,2504,189,31,46], 5),
    ("I have a clear understanding of BREATHE study recommendations from my report. ", [1300,2603,163,22,37], 5),
    ("I am confident that my breast cancer risk classification in my report is reliable.", [891,2498,676,29,31], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Relieved.", [1051,2098,823,131,22], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Happy. ", [1017,2031,897,154,26], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Motivated. ", [837,2066,1097,106,19], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Regretful. ", [55,183,906,1974,1007], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Disbelief. ", [28,194,1081,1890,932], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Anxious. ", [32,426,1107,1747,813], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Worried. ", [37,422,1075,1773,818], 5),
    ("Since receiving my report on breast cancer risk classification, I feel Stressed out.  ", [35,258,1131,1797,904], 5),
    ("After learning about my breast cancer risk classification: What do you think is your chance of getting breast cancer?", [628,680,579,1807,353,56,22], 7),
    ("Learning about my breast cancer risk classification has affected my ability to go on with my day-to-day task. ", [210,681,946,1594,694], 5),
    ("After learning about my breast cancer risk classification: I will make changes to my lifestyle. ", [384,2167,1194,318,62], 5),
    ("After learning about my breast cancer risk classification: I will make changes to my screening habits.", [416,2264,1019,358,68], 5),
    ("Knowing my risk classification including my genetic risk for developing cancer is important.", [1278,2479,335,26,7], 5),
    ("Knowing my risk classification including my genetic risk for cancer will motivate me to attend cancer screening according to my risk level.  ", [1115,2536,428,36,10], 5),
    ("I would like to know my genetic risk classification for other health conditions, if available.  ", [1176,2375,489,75,10], 5),
]

tvd_runs = []
jsd_runs = []
wass_runs = []

for _ in range(n_trials):
    tvd_questions = []
    jsd_questions = []
    wass_questions = []

    for question, counts, k in rows_exp2:
        actual = np.array(counts) / np.sum(counts)

        sampled_counts = np.random.multinomial(n_agents, np.ones(k) / k)
        rand_sample = sampled_counts / n_agents

        support = np.arange(1, k + 1)

        tvd_questions.append(tvd(actual, rand_sample))
        wass_questions.append(
            wasserstein_distance(
                support, support,
                u_weights=actual,
                v_weights=rand_sample
            ) / (k - 1)
        )
        jsd_questions.append(jensenshannon(actual, rand_sample, base=2))

    tvd_runs.append(np.mean(tvd_questions))
    jsd_runs.append(np.mean(jsd_questions))
    wass_runs.append(np.mean(wass_questions))

print("#" * 50)
print("Experiment 2 (Random Baseline)")
print("#" * 50)

print(f"TVD: {np.mean(tvd_runs):.4f} ± {np.std(tvd_runs):.4f}")
print(f"Jensen Shannon Distance: {np.mean(jsd_runs):.4f} ± {np.std(jsd_runs):.4f}")
print(f"Wasserstein mean: {np.mean(wass_runs):.4f} ± {np.std(wass_runs):.4f}")

#####################################
# Calculate the Upper Bound (Human) Baselines
####################################

def resample_question_distributions(
    df, question_cols, n_samples=50, n_iterations=100
):
    """Resamples individuals and returns a nested dictionary of structured
    probability distributions for each question.
    """
    final_dict = {}

    for q in question_cols:
        # get the sorted unique options for this specific question
        opts = sorted(df[q].dropna().unique())

        n_opts = len(opts)

        # mapping from option name to its index position for fast lookups
        opt_to_idx = {opt: idx for idx, opt in enumerate(opts)}

        # Initialize an empty array to hold the distributions: shape (iterations, choices)
        prob_matrix = np.zeros((n_iterations, n_opts))

        for i in range(n_iterations):
            # Resample 50 individuals with replacement
            sample_series = df[q].sample(n=n_samples, replace=True)

            # Get raw counts of the sample
            counts = sample_series.value_counts(normalize=True)

            # Fill the matrix row quickly using our index map
            for opt, prob in counts.items():
                if opt in opt_to_idx:  # Guard against unexpected NaNs
                    prob_matrix[i, opt_to_idx[opt]] = prob

        avg_distribution = np.mean(prob_matrix, axis=0)
        # 3. Store the clean result in the dictionary
        final_dict[q] = {
                "options": [s[0] if any(c.isdigit() for c in s) else s for opt in opts for s in [str(opt)]],
                "distributions": prob_matrix,
            }
    return final_dict

indiv_df = pd.read_csv("Individual_Data.csv")
post_intervention_qns = [
    "How would you rate your overall health during the past week?",
    "How would you rate your overall quality of life during the past week?",
    "I have a clear understanding of my breast cancer risk classification from my report.",
    "I have a clear understanding of BREATHE study recommendations from my report.",
    "I am confident that my breast cancer risk classification in my report is reliable.",
    "Relieved",
    "Happy",
    "Motivated",
    "Regretful",
    "Disbelief",
    "Anxious",
    "Worried",
    "Stressed out",
    "What do you think is your chance of getting breast cancer?",
    "Learning about my breast cancer risk classification has affected my ability to go on with my day-to-day task.",
    "I will make changes to my lifestyle.",
    "I will make changes to my screening habits.",
    "Knowing my risk classification including my genetic risk for developing cancer is important.",
    "Knowing my risk classification including my genetic risk for cancer will motivate me to attend cancer screening according to my risk level.",
    "I would like to know my genetic risk classification for other health conditions, if available."
]
resampled_data = resample_question_distributions(
    df=indiv_df,
    question_cols=post_intervention_qns,
    n_samples=n_agents,  
    n_iterations=n_trials,  
)

def evaluate_resampled_distributions(
    resampled_data,
    ground_truth_df,
    qkm,
    compute_wd=True,
):
    def get_gt_map(row):
        counts = [float(c.strip()) for c in str(row["ground_truth_counts"]).split(",")]
        opts = [o.strip() for o in str(row["options"]).split(",")]
        
        return dict(zip(opts, counts))

    results = {}

    for _, row in ground_truth_df.iterrows():
        q_name_long = row["question"]
        q_name = qkm.loc[qkm["Question"] == q_name_long, "Key"].values[0]
        if q_name not in resampled_data:
            continue

        master_opts = resampled_data[q_name]["options"]
        runs_matrix = resampled_data[q_name]["distributions"]

        gt_raw_map = get_gt_map(row)
        ordered_gt_counts = np.array([gt_raw_map.get(opt, 0.0) for opt in master_opts])
        if ordered_gt_counts.sum() == 0:
            continue

        gt_dist = ordered_gt_counts / ordered_gt_counts.sum()

        n_iterations = runs_matrix.shape[0]
        tvd_runs = np.zeros(n_iterations)
        jsd_runs = np.zeros(n_iterations)
        wd_runs = np.zeros(n_iterations) if compute_wd else None

        for idx in range(n_iterations):
            pred_dist = runs_matrix[idx]

            tvd_runs[idx] = 0.5 * np.abs(pred_dist - gt_dist).sum()
            jsd_runs[idx] = jensenshannon(gt_dist, pred_dist, base=2)

            if compute_wd:
                wd_runs[idx] = wasserstein_distance(
                    master_opts,
                    master_opts,
                    u_weights=gt_dist,
                    v_weights=pred_dist,
                ) / (len(master_opts) - 1)

        results[q_name] = {
            "TVD_Mean": np.mean(tvd_runs),
            "TVD_Std": np.std(tvd_runs),
            "JSD_Mean": np.mean(jsd_runs),
            "JSD_Std": np.std(jsd_runs),
            "TVD": f"{np.mean(tvd_runs):.3f} ± {np.std(tvd_runs):.3f}",
            "JSD": f"{np.mean(jsd_runs):.3f} ± {np.std(jsd_runs):.3f}",
        }

        if compute_wd:
            results[q_name].update({
                "WD_Mean": np.mean(wd_runs),
                "WD_Std": np.std(wd_runs),
                "WD": f"{np.mean(wd_runs):.3f} ± {np.std(wd_runs):.3f}",
            })

    return pd.DataFrame.from_dict(results, orient="index")

resampled_data = resample_question_distributions(
    df=indiv_df,
    question_cols=post_intervention_qns,
    n_samples=50,
    n_iterations=10,
)

qkm = pd.read_csv("01_MODEL_INPUTS/Question_DataFrame_Column_Map.csv")
ground_truth_df = pd.read_csv("01_MODEL_INPUTS/post_intervention_qns_v2.csv")

tvd_summary_df = evaluate_resampled_distributions(resampled_data, ground_truth_df, qkm)
print("#" * 50)
print("Experiment 2 (post-intervention) (Upper Bound)")
print("#" * 50)
print(f"TVD: {tvd_summary_df['TVD_Mean'].mean():.3f} ± {tvd_summary_df['TVD_Std'].std():.3f}")
print(f"JSD: {tvd_summary_df['JSD_Mean'].mean():.3f} ± {tvd_summary_df['JSD_Std'].std():.3f}")
print(f"WD: {tvd_summary_df['WD_Mean'].mean():.3f} ± {tvd_summary_df['WD_Std'].std():.3f}")


#############
# Experiment 1 Upper Bound
#############

pre_intervention_qns = [
    "What do you think is your chance of getting breast cancer",
    "Would you say you agree that there is not much you can do to lower your chances of getting breast cancer",
    "Would you say you agree that there is not much you can do to lower your chances of dying from breast cancer",
    "I do not have any family history of breast cancer therefore I will not get breast cancer",
    "I am still young therefore I will not get breast cancer",
    "I am still young therefore I do not need to screen for breast cancer",
    "I have given birth therefore I will not get breast cancer",
    "I have breastfed therefore I will not get breast cancer",
    "I can prevent myself from getting breast cancer by eating healthily exercising not drinking alcohol and not smoking",
    "If breast cancer is detected early chances of surviving is high",
    "Breast cancer screening is embarrassing",
    "Breast cancer screening is expensive",
    "Mammogram can trigger cancer cells to grow",
    "After knowing the above would you be more willing to attend regular screening"
]
resampled_data_pre_intervention = resample_question_distributions(
    df=indiv_df,
    question_cols=pre_intervention_qns,
    n_samples=n_agents,  
    n_iterations=n_trials,  
)
ground_truth_df_pre = pd.read_csv("01_MODEL_INPUTS/pre_intervention_questions_riskpercep+edu_v2.csv")
tvd_summary_df_pre = evaluate_resampled_distributions(resampled_data_pre_intervention, ground_truth_df_pre, qkm, compute_wd=False)

print("#" * 50)
print("Experiment 1 - Pre intervention (Upper Bound)")
print("#" * 50)
print(f"TVD: {tvd_summary_df_pre['TVD_Mean'].mean():.3f} ± {tvd_summary_df_pre['TVD_Std'].std():.3f}")
print(f"JSD: {tvd_summary_df_pre['JSD_Mean'].mean():.3f} ± {tvd_summary_df_pre['JSD_Std'].std():.3f}")


#####################################
# Majority Vote Baseline
#####################################

def evaluate_majority_vote_baseline(df, question_cols, qkm, ground_truth_path, n_trials=10, compute_wd=True):
    ground_truth_df = pd.read_csv(ground_truth_path)
    
    def get_gt_map(row):
        counts = [float(c.strip()) for c in str(row["ground_truth_counts"]).split(",")]
        opts = [o.strip() for o in str(row["options"]).split(",")]
        return dict(zip(opts, counts))

    trial_tvd_means = []
    trial_jsd_means = []
    trial_wd_means = [] if compute_wd else None

    for _ in range(n_trials):
        q_tvd_list, q_jsd_list, q_wd_list = [], [], []

        for _, row in ground_truth_df.iterrows():
            q_name_long = row["question"]
            matches = qkm.loc[qkm["Question"] == q_name_long, "Key"]
            if matches.empty:
                continue
            q_name = matches.values[0]
            if q_name not in question_cols or q_name not in df.columns:
                continue

            gt_raw_map = get_gt_map(row)
            master_opts = list(gt_raw_map.keys())
            
            ordered_gt_counts = np.array([gt_raw_map.get(opt, 0.0) for opt in master_opts])
            if ordered_gt_counts.sum() == 0:
                continue
            gt_dist = ordered_gt_counts / ordered_gt_counts.sum()

            # Majority vote prediction: Find the single most frequent option in the dataset
            valid_responses = df[q_name].dropna()
            if len(valid_responses) == 0:
                continue
            mode_opt = valid_responses.mode()[0]

            # Construct degenerate distribution (1.0 at the mode option, 0.0 otherwise)
            pred_dist = np.array([1.0 if str(opt) == str(mode_opt) else 0.0 for opt in master_opts])
            if pred_dist.sum() > 0:
                pred_dist = pred_dist / pred_dist.sum()
            else:
                pred_dist = np.ones(len(master_opts)) / len(master_opts)

            q_tvd_list.append(tvd(gt_dist, pred_dist))
            q_jsd_list.append(jensenshannon(gt_dist, pred_dist, base=2))
            if compute_wd:
                support = np.arange(1, len(master_opts) + 1)
                wd_val = wasserstein_distance(support, support, u_weights=gt_dist, v_weights=pred_dist)
                if len(master_opts) > 1:
                    wd_val /= (len(master_opts) - 1)
                q_wd_list.append(wd_val)

        if q_tvd_list:
            trial_tvd_means.append(np.mean(q_tvd_list))
            trial_jsd_means.append(np.mean(q_jsd_list))
            if compute_wd:
                trial_wd_means.append(np.mean(q_wd_list))

    results = {
        "TVD_Mean": np.mean(trial_tvd_means), "TVD_Std": np.std(trial_tvd_means),
        "JSD_Mean": np.mean(trial_jsd_means), "JSD_Std": np.std(trial_jsd_means)
    }
    if compute_wd:
        results.update({
            "WD_Mean": np.mean(trial_wd_means), "WD_Std": np.std(trial_wd_means)
        })
    return results

print("\n" + "#" * 50)
print("Majority Vote Baseline - Pre-Intervention")
print("#" * 50)
mv_pre = evaluate_majority_vote_baseline(indiv_df, pre_intervention_qns, qkm, "01_MODEL_INPUTS/pre_intervention_questions_riskpercep+edu_v2.csv", n_trials=n_trials, compute_wd=False)
print(f"TVD: {mv_pre['TVD_Mean']:.3f} ± {mv_pre['TVD_Std']:.3f}")
print(f"JSD: {mv_pre['JSD_Mean']:.3f} ± {mv_pre['JSD_Std']:.3f}")

print("\n" + "#" * 50)
print("Majority Vote Baseline - Post-Intervention")
print("#" * 50)
mv_post = evaluate_majority_vote_baseline(indiv_df, post_intervention_qns, qkm, "01_MODEL_INPUTS/post_intervention_qns_v2.csv", n_trials=n_trials, compute_wd=True)
print(f"TVD: {mv_post['TVD_Mean']:.3f} ± {mv_post['TVD_Std']:.3f}")
print(f"JSD: {mv_post['JSD_Mean']:.3f} ± {mv_post['JSD_Std']:.3f}")
print(f"WD:  {mv_post['WD_Mean']:.3f} ± {mv_post['WD_Std']:.3f}")


#####################################
# Split-Sample Discrepancy Baseline (based on decidable ratio)
#####################################

def evaluate_split_sample_baseline(df, question_cols, split_ratio=0.5, n_iterations=100, compute_wd=True):
    valid_qns = [q for q in question_cols if q in df.columns]
    
    trial_tvd_means = []
    trial_jsd_means = []
    trial_wd_means = [] if compute_wd else None

    for _ in range(n_iterations):
        shuffled_df = df.sample(frac=1.0, random_state=rng).reset_index(drop=True)
        split_idx = int(len(shuffled_df) * split_ratio)
        
        sub1 = shuffled_df.iloc[:split_idx]
        sub2 = shuffled_df.iloc[split_idx:]

        q_tvd, q_jsd, q_wd = [], [], []

        for q in valid_qns:
            opts = sorted(df[q].dropna().unique())
            if len(opts) == 0:
                continue
            
            c1 = sub1[q].value_counts(normalize=True).reindex(opts, fill_value=0.0)
            c2 = sub2[q].value_counts(normalize=True).reindex(opts, fill_value=0.0)

            p1 = c1.to_numpy()
            p2 = c2.to_numpy()

            q_tvd.append(tvd(p1, p2))
            q_jsd.append(jensenshannon(p1, p2, base=2))
            if compute_wd:
                support = np.arange(1, len(opts) + 1)
                wd_val = wasserstein_distance(support, support, u_weights=p1, v_weights=p2)
                if len(opts) > 1:
                    wd_val /= (len(opts) - 1)
                q_wd.append(wd_val)

        # Average across all questions for this specific run
        if q_tvd:
            trial_tvd_means.append(np.mean(q_tvd))
            trial_jsd_means.append(np.mean(q_jsd))
            if compute_wd:
                trial_wd_means.append(np.mean(q_wd))

    # Aggregate (mean and std) across the run-level averages
    summary = {
        "TVD_Mean": np.mean(trial_tvd_means), "TVD_Std": np.std(trial_tvd_means),
        "JSD_Mean": np.mean(trial_jsd_means), "JSD_Std": np.std(trial_jsd_means)
    }
    if compute_wd:
        summary.update({
            "WD_Mean": np.mean(trial_wd_means), "WD_Std": np.std(trial_wd_means)
        })
    return summary

print("\n" + "#" * 50)
print(f"Split-Sample Baseline ({int(split_ratio*100)}/{int((1-split_ratio)*100)}) - Pre-Intervention")
print("#" * 50)
split_pre = evaluate_split_sample_baseline(indiv_df, pre_intervention_qns, split_ratio=split_ratio, n_iterations=n_trials, compute_wd=False)
print(f"TVD: {split_pre['TVD_Mean']:.3f} ± {split_pre['TVD_Std']:.3f}")
print(f"JSD: {split_pre['JSD_Mean']:.3f} ± {split_pre['JSD_Std']:.3f}")

print("\n" + "#" * 50)
print(f"Split-Sample Baseline ({int(split_ratio*100)}/{int((1-split_ratio)*100)}) - Post-Intervention")
print("#" * 50)
split_post = evaluate_split_sample_baseline(indiv_df, post_intervention_qns, split_ratio=split_ratio, n_iterations=n_trials, compute_wd=True)
print(f"TVD: {split_post['TVD_Mean']:.3f} ± {split_post['TVD_Std']:.3f}")
print(f"JSD: {split_post['JSD_Mean']:.3f} ± {split_post['JSD_Std']:.3f}")
print(f"WD:  {split_post['WD_Mean']:.3f} ± {split_post['WD_Std']:.3f}")