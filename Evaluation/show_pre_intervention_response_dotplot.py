import ast
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import textwrap
from rapidfuzz import process, fuzz


def extract_avg_table(path_template, questions_df, runs=range(0, 5), **kwargs):
    agg_dfs = []
    for i in runs:
        try:
            path = path_template.format(run=i, **kwargs)
            # print(path)
            df = pd.read_csv(path)
            df["Run"] = i
            agg_dfs.append(df)
        except FileNotFoundError:
            continue

    combined_df = pd.concat(agg_dfs, ignore_index=True)
    question_themes_df = pd.read_csv(questions_df)

    # the questions are named differently slightly, so we find closest match
    def fuzzy_match(question):
        reference_questions = question_themes_df["question"].dropna().unique()
        match = process.extractOne(question, reference_questions)
        if match and match[1] >= 90:  
            return match[0]
        return None

    # find closest question
    combined_df["matched_question"] = combined_df["Question"].apply(fuzzy_match)
    combined_df = combined_df.merge(
        question_themes_df[["question", "Section_Type", "options"]],
        left_on="matched_question",
        right_on="question",
        how="left"
    )
    dict_cols = ["Ground Truth Probs", "Soft Predicted Probs", "Hard Predicted Probs"]
    for col in dict_cols:
        if col in combined_df.columns:
            combined_df[col] = combined_df[col].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )

    def custom_mean(series):
        first_val = series.iloc[0]
        if isinstance(first_val, dict): # average of the probability dists in the csvs
            keys = first_val.keys()
            avg_dict = {}
            for k in keys:
                values = [d[k] for d in series if isinstance(d, dict) and k in d]
                if values:
                    avg_dict[k] = sum(values) / len(values)
            return avg_dict
        return first_val
        
    return combined_df.groupby("question", as_index=False, dropna=False).agg(custom_mean)

def compute_mean_stats(row, col_name):
    d = row[col_name]
    if not isinstance(d, dict) or not d: 
        return pd.Series({'mean': np.nan, 'scale_group': 'ordinal'})
    
    options_str = str(row.get('options', ''))
    try:
        raw_keys = ast.literal_eval(options_str) if options_str.startswith('[') else list(d.keys())
    except:
        raw_keys = list(d.keys())

    is_categorical = any(any(term in str(k).lower() for term in ['agree', 'disagree', 'yes', 'no']) for k in raw_keys)
    scale_group = 'categorical' if is_categorical else 'ordinal'
    probs = np.array([float(d.get(opt, 0)) for opt in raw_keys])
    if probs.sum() <= 0: 
        return pd.Series({'mean': np.nan, 'scale_group': scale_group})
    
    probs = probs / probs.sum()
    keys = np.arange(1, len(raw_keys) + 1, dtype=float)
    mean_val = np.sum(keys * probs)
    
    return pd.Series({'mean': mean_val, 'scale_group': scale_group})

def process_df(df, name):
    res = df[['Question', 'Section_Type', 'options', 'question']].copy()
    gt_s = df.apply(lambda r: compute_mean_stats(r, 'Ground Truth Probs'), axis=1)
    pred_s = df.apply(lambda r: compute_mean_stats(r, 'Soft Predicted Probs'), axis=1)
    
    res['GT_Mean'] = gt_s['mean']
    res['Scale_Group'] = gt_s['scale_group']
    res[f'{name}_Mean'] = pred_s['mean']

    return res

def plot_split_dot_plot(combined_df, names):

    if 'Section_Type' in combined_df.columns:
        combined_df = combined_df.sort_values(by=['Section_Type', 'question']).reset_index(drop=True)

    cat_df = combined_df[combined_df['Scale_Group'] == 'categorical'].reset_index(drop=True)
    ord_df = combined_df[combined_df['Scale_Group'] == 'ordinal'].reset_index(drop=True)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(13, 9), sharex=False, gridspec_kw={'height_ratios': [max(2, len(cat_df)), max(2, len(ord_df)*0.25)]})
    
    shades = [plt.cm.Blues(x) for x in np.linspace(0.98, 0.3, len(names))]

    if not cat_df.empty:
        ax = axes[0]
        y_cat = np.arange(len(cat_df))
        ax.scatter(cat_df['GT_Mean'], y_cat, color='black', label='Ground Truth', zorder=3, s=80, marker='D')
        
        for i, name in enumerate(names):
            pred_col = f'{name}_Mean'
            ax.scatter(cat_df[pred_col], y_cat, color=shades[i], label=name, zorder=3, s=200 - i * 40, alpha=0.6)
            for idx, row in cat_df.iterrows():
                ax.hlines(y=idx, xmin=min(row['GT_Mean'], row[pred_col]), xmax=max(row['GT_Mean'], row[pred_col]), color=shades[i], linestyle='--', alpha=0.4, zorder=1)

        labels_cat = []
        for idx, row in cat_df.iterrows():
            q = str(row['question']).split('(')[0].strip()
            sec = str(row.get('Section_Type', ''))
            prefix = fr"$\mathbf{{[{sec}]}}$ " if sec and sec != 'nan' else ""
            labels_cat.append('\n'.join(textwrap.wrap(prefix + q, width=80)))

        ax.set_ylim(len(cat_df) - 0.5, -0.5)
        ax.set_yticks(y_cat)
        ax.set_yticklabels(labels_cat, fontsize=8)
        ax.set_xlim(0.8, 2.2)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Agree', 'Disagree'])
        ax.set_title("Categorical Questions (Agree / Disagree Scale)", fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, axis='x', alpha=0.3)
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')

    if not ord_df.empty:
        ax = axes[1]
        y_ord = np.arange(len(ord_df))
        ax.scatter(ord_df['GT_Mean'], y_ord, color='black', label='Ground Truth', zorder=3, s=60, marker='D')
        
        for i, name in enumerate(names):
            pred_col = f'{name}_Mean'
            ax.scatter(ord_df[pred_col], y_ord, color=shades[i], label=name, zorder=3, s=150 - i * 30, alpha=0.6)
            for idx, row in ord_df.iterrows():
                ax.hlines(y=idx, xmin=min(row['GT_Mean'], row[pred_col]), xmax=max(row['GT_Mean'], row[pred_col]), color=shades[i], linestyle='--', alpha=0.4, zorder=1)

        labels_ord = []
        MAX_LINES = 2
        LINE_WIDTH = 75
        for idx, row in ord_df.iterrows():
            q = str(row['Question']).split('(')[0].strip()
            sec = str(row.get('Section_Type', ''))
            prefix = fr"$\mathbf{{[{sec}]}}$ " if sec and sec != 'nan' else ""

            wrapped = textwrap.wrap(prefix + q, width=LINE_WIDTH)

            if len(wrapped) > MAX_LINES:
                wrapped = wrapped[:MAX_LINES]
                wrapped[-1] = textwrap.shorten(
                    wrapped[-1],
                    width=LINE_WIDTH,
                    placeholder="..."
                )

            labels_ord.append('\n'.join(wrapped))


        ax.set_ylim(len(ord_df) - 0.5, -0.5)  
        ax.set_yticks(y_ord)
        ax.set_yticklabels(labels_ord, fontsize=8)
        ax.set_xlim(0.8, 7.2)
        ax.set_xticks(np.arange(1, 8, 1))
        ax.set_title("Ordinal Questions (1=Strongly Disagree, 7=Strongly Agree)", fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, axis='x', alpha=0.3)

    plt.tight_layout()
    plt.show()

template = "02_MODEL_OUTPUTS/EXP1_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP1_{MODEL}_RUN{run}_{RUN_TYPE}/Experiment1_Comparison.csv"
df1 = extract_avg_table(template, MODEL="google_gemma-4-e4b", questions_df="01_MODEL_INPUTS/pre_intervention_questions_v3.csv", RUN_TYPE="indivdata_v2")
df2 = extract_avg_table(template, MODEL="google_gemma-4-e4b", questions_df="01_MODEL_INPUTS/pre_intervention_questions_v3.csv", RUN_TYPE="aggdata_v2")
df3 = extract_avg_table(template, MODEL="google_gemma-4-e4b", questions_df="01_MODEL_INPUTS/pre_intervention_questions_v3.csv", RUN_TYPE="minimalprofile_v2")
df4 = extract_avg_table(template, MODEL="google_gemma-4-e4b", questions_df="01_MODEL_INPUTS/pre_intervention_questions_v3.csv", RUN_TYPE="ageonly_v2")
df5 = extract_avg_table(template, MODEL="google_gemma-4-e4b", questions_df="01_MODEL_INPUTS/pre_intervention_questions_v3.csv", RUN_TYPE="zeroshot_v2")


# template = "02_MODEL_OUTPUTS/EXP1_Qwen_Prompt_Template_Variant 1_temperature 0.6_redo/50_Agents_EXP1_{MODEL}_RUN{run}_{RUN_TYPE}/Experiment1_Comparison.csv"
# df1 = extract_avg_table(template, questions_df="01_MODEL_INPUTS/pre_intervention_questions_v4.csv", MODEL="qwen3.5-9b-mlx", RUN_TYPE="indivdata_v3")
# df2 = extract_avg_table(template, questions_df="01_MODEL_INPUTS/pre_intervention_questions_v4.csv", MODEL="qwen3.5-9b-mlx", RUN_TYPE="aggdata_v3")
# df3 = extract_avg_table(template, questions_df="01_MODEL_INPUTS/pre_intervention_questions_v4.csv", MODEL="qwen3.5-9b-mlx", RUN_TYPE="minimalprofile_v3")
# df4 = extract_avg_table(template, questions_df="01_MODEL_INPUTS/pre_intervention_questions_v4.csv", MODEL="qwen3.5-9b-mlx", RUN_TYPE="ageonly_v3")
# df5 = extract_avg_table(template, questions_df="01_MODEL_INPUTS/pre_intervention_questions_v4.csv", MODEL="qwen3.5-9b-mlx", RUN_TYPE="zeroshot_v3")

dfs = [df1, df2, df3, df4, df5]
names = ['Individual', 'Aggregate', 'Minimal', 'Age', 'Zero Shot']

processed = [process_df(d, n) for d, n in zip(dfs, names)]
combined = processed[0]
for n, p in zip(names[1:], processed[1:]): 
    combined = combined.merge(p[['Question', f'{n}_Mean', 'Scale_Group']], on=['Question', 'Scale_Group'])

print(combined[["Question", "Aggregate_Mean"]])
plot_split_dot_plot(combined, names)