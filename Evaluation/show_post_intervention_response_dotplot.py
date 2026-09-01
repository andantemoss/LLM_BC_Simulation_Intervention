import ast, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import textwrap
import matplotlib.colors as mcolors
import colorsys

def extract_avg_table(path_template, runs=range(0, 5), **kwargs):
    agg_dfs = []
    for i in runs:
        try:
            path = path_template.format(run=i, **kwargs)
            
            df = pd.read_csv(path)
            df["Run"] = i
            agg_dfs.append(df)
        except FileNotFoundError:
            print(f"Path Not found: {path}")
            continue

    combined_df = pd.concat(agg_dfs, ignore_index=True)

    question_themes_df = pd.read_csv("01_MODEL_INPUTS/post_intervention_qns.csv")
    combined_df = pd.merge(combined_df, question_themes_df[["question", "Section_Type"]], left_on="Question", right_on="question", how="left")
    # print(combined_df.shape)
    # print(combined_df.head())


    dict_cols = ["Ground Truth Probs", "Soft Predicted Probs", "Soft Predicted Probs"]
    for col in dict_cols:
        if col in combined_df.columns:
            # Safely evaluate stringified dictionaries into actual Python dicts
            combined_df[col] = combined_df[col].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )

    def custom_mean(series):
        first_val = series.iloc[0]

        # If the column contains dictionaries, average their matching keys across runs
        if isinstance(first_val, dict):
            keys = first_val.keys()
            avg_dict = {}
            for k in keys:
                # Extract the value for key 'k' across all rows in this group and take the mean
                values = [d[k] for d in series if isinstance(d, dict) and k in d]
                if values:
                    avg_dict[k] = sum(values) / len(values)
            return avg_dict

        # Otherwise, if it's a standard numeric column, compute the regular mean
        elif pd.api.types.is_numeric_dtype(series):
            return series.mean()

        # Fallback for non-numeric, non-dict columns (e.g., text)
        return first_val

    mean_df = combined_df.groupby("Question", as_index=False).agg(custom_mean)
    return mean_df


def compute_stats(d):
    if not isinstance(d, dict) or not d: 
        return pd.Series({'mean': np.nan, 'median': np.nan, 'mode': np.nan})
    keys, probs = np.array([float(k) for k in d]), np.array(list(d.values()))
    if probs.sum() <= 0: 
        return pd.Series({'mean': np.nan, 'median': np.nan, 'mode': np.nan})
    probs = probs / probs.sum()
    mean_val = np.sum(keys * probs)
    sorted_idx = np.argsort(keys)
    keys_s, probs_s, cum_probs = keys[sorted_idx], probs[sorted_idx], np.cumsum(probs[sorted_idx])
    med_idx = np.searchsorted(cum_probs, 0.5)
    return pd.Series({'mean': mean_val, 'median': keys_s[med_idx] if med_idx < len(keys_s) else keys_s[-1], 'mode': keys_s[np.argmax(probs_s)]})


def process_df(df, name):
    res = df[['Question', 'Section_Type']].copy()
    gt_s, pred_s = df['Ground Truth Probs'].apply(compute_stats), df['Soft Predicted Probs'].apply(compute_stats)
    res['GT_Mean'], res['GT_Median'], res['GT_Mode'] = gt_s['mean'], gt_s['median'], gt_s['mode']
    res[f'{name}_Mean'], res[f'{name}_Median'], res[f'{name}_Mode'] = pred_s['mean'], pred_s['median'], pred_s['mode']
    return res


def plot_multi_dot_plot(combined_df, names, stat_type='Mean'):
    # Sort by Section_Type so themes group together naturally
    if 'Section_Type' in combined_df.columns:
        combined_df = combined_df.sort_values(by=['Section_Type', 'Question']).reset_index(drop=True)

    plt.figure(figsize=(16, max(6, len(combined_df)*0.45)))
    y = np.arange(len(combined_df['Question']))
    gt_col = f'GT_{stat_type}'
    
    plt.rcParams.update({"text.usetex": False})
    plt.scatter(combined_df[gt_col], y, color='black', label='Ground Truth', zorder=3, s=80, marker='D')
    
    # Generate different shades of the same color
    shades = [plt.cm.Blues(x) for x in np.linspace(0.98, 0.3, len(names))]
    
    for i, name in enumerate(names):
        pred_col = f'{name}_{stat_type}'
        color = shades[i]

        marker_size = 200 - i * 40
        plt.scatter(combined_df[pred_col], y, color=color, label=name, zorder=3, s=marker_size, alpha=0.6)
        for idx, row in combined_df.iterrows():
            plt.hlines(y=idx, xmin=min(row[gt_col], row[pred_col]), xmax=max(row[gt_col], row[pred_col]), color=color, linestyle='--', alpha=0.4, zorder=1)
            
    # Include Section_Type prefix cleanly in the wrapped labels
    formatted_labels = []
    for idx, row in combined_df.iterrows():
        q = str(row['Question'])
        sec = str(row.get('Section_Type', ''))
        cleaned_q = q.split('(')[0].strip()
        
        # prefix = f"[{sec}] " if sec and sec != 'nan' else ""
        prefix = fr"$\mathbf{{[{sec}]}}$ " if sec and sec != 'nan' else ""
        wrapped = '\n'.join(textwrap.wrap(prefix + cleaned_q, width=80))
        formatted_labels.append(wrapped[:160] + '...' if len(wrapped) >= 160 else wrapped)

    plt.yticks(y, formatted_labels, fontsize=8) 
    
    
    plt.xticks(np.arange(1, 3, 1) if 'Agree' in str(combined_df.columns) else np.arange(1, 8, 1))
    plt.xlim(0.8, 2.2 if 'Agree' in str(combined_df.columns) else 7.2)
    # plt.xlabel(f'Likert scale ({stat_type})')
    scale_guide = (
        "Scale Reference:\n"
        "• 1 = Very Poor ...  7 = Excellent \n"
        "• 1 = Strongly Agree ... 5 = Strongly Disagree"
    )
    plt.xlabel(f'Likert Scale Value ({stat_type})\n\n{scale_guide}', fontsize=9, loc='center')
    # plt.title(f'Post-intervention ({stat_type}) Grouped by Section Type')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# # Example usage:
template = "02_MODEL_OUTPUTS/50_Agents_EXP2_{MODEL}_RUN{run}_{RUN_TYPE}/Experiment2_Post-Intervention-Comparison.csv"
df1 = extract_avg_table(template, MODEL="google_gemma-4-e4b", RUN_TYPE="indiv_v2")
df2 = extract_avg_table(template, MODEL="google_gemma-4-e4b", RUN_TYPE="aggdata_v2")
df3 = extract_avg_table(template, MODEL="google_gemma-4-e4b", RUN_TYPE="minimaldemographics_v2")
df4 = extract_avg_table(template, MODEL="google_gemma-4-e4b", RUN_TYPE="zeroshot_age_v2")
df5 = extract_avg_table(template, MODEL="google_gemma-4-e4b", RUN_TYPE="zeroshot_v2")

# df1 = extract_avg_table(template, MODEL="qwen3.5-9b-mlx", RUN_TYPE="indiv_v2")
# df2 = extract_avg_table(template, MODEL="qwen3.5-9b-mlx", RUN_TYPE="aggdata_v2")
# df3 = extract_avg_table(template, MODEL="qwen3.5-9b-mlx", RUN_TYPE="minimaldemographics_v2")
# df4 = extract_avg_table(template, MODEL="qwen3.5-9b-mlx", RUN_TYPE="zeroshot_age_v2")
# df5 = extract_avg_table(template, MODEL="qwen3.5-9b-mlx", RUN_TYPE="zeroshot_v2")

dfs = [df1, df2, df3, df4, df5]
names = ['Individual', 'Aggregate', 'Minimal', 'Age', 'Zero Shot']
processed = [process_df(d, n) for d, n in zip(dfs, names)]
combined = processed[0]
for n, p in zip(names[1:], processed[1:]): combined = combined.merge(p[['Question', f'{n}_Mean', f'{n}_Median', f'{n}_Mode']], on='Question')
print(combined)
# combined.to_csv("Evaluation/Sentiment.csv")
plot_multi_dot_plot(combined, names, stat_type='Mean') # Options: 'Mean', 'Median', 'Mode'

