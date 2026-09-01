import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import textwrap
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import umap.umap_ as umap
import statsmodels.formula.api as smf


# MODEL_ID = "qwen3.5-9b-mlx"
MODEL_ID = "google_gemma-4-e4b"
all_dfs = []

for i in range(5):
    file_path = f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_{MODEL_ID}_RUN{i}_aggdata_v2/Experiment2_Post-Intervention_user_responses.csv"    
    df = pd.read_csv(file_path)
    df["run_id"] = i  
    all_dfs.append(df)

aggregate_profile_agents_resp = pd.concat(all_dfs, ignore_index=True)
aggregate_profile_agents_resp

all_dfs = []
for i in range(5):
    file_path = f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_{MODEL_ID}_RUN{i}_indiv_v2/Experiment2_Post-Intervention_user_responses.csv"    
    df = pd.read_csv(file_path)
    df["run_id"] = i  
    all_dfs.append(df)

indiv_profile_agents_resp = pd.concat(all_dfs, ignore_index=True)
indiv_profile_agents_resp


all_dfs = []
for i in range(5):
    file_path = f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_{MODEL_ID}_RUN{i}_zeroshot_age_v2/Experiment2_Post-Intervention_user_responses.csv"    
    df = pd.read_csv(file_path)
    df["run_id"] = i  
    all_dfs.append(df)

age_profile_agents_resp = pd.concat(all_dfs, ignore_index=True)
age_profile_agents_resp

all_dfs = []
for i in range(5):
    file_path = f"/Users/gislab/Documents/Kenneth_Agents/02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_{MODEL_ID}_RUN{i}_minimaldemographics_v2/Experiment2_Post-Intervention_user_responses.csv"    
    df = pd.read_csv(file_path)
    df["run_id"] = i  
    all_dfs.append(df)

minimal_agents_resp = pd.concat(all_dfs, ignore_index=True)
minimal_agents_resp

all_dfs = []
for i in range(5):
    file_path = (
        f"/Users/gislab/Documents/Kenneth_Agents/"
        f"02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_{MODEL_ID}_RUN{i}_zeroshot_v2/"
        "Experiment2_Post-Intervention_user_responses.csv"
    )

    try:
        df = pd.read_csv(file_path)
        df["run_id"] = i
        all_dfs.append(df)
    except FileNotFoundError:
        print(f"File not found, skipping: {file_path}")

zeroshot_agents_resp = pd.concat(all_dfs, ignore_index=True)
zeroshot_agents_resp

model = SentenceTransformer("all-MiniLM-L6-v2")


def compute_similarity(df, method_name):
    rows = []

    for question, group in df.groupby("question"):

        texts = group["reasoning"].dropna().tolist()

        if len(texts) < 2:
            continue

        emb = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        sim = cosine_similarity(emb)

        mask = ~np.eye(len(sim), dtype=bool)
        avg_word_length = np.mean([len(text.split()) for text in texts])


        rows.append({
            "Question": question,
            "Method": method_name,
            "Similarity": sim[mask].mean(),
            "Avg_Word_Length": avg_word_length,
        })

    return pd.DataFrame(rows)


age = compute_similarity(age_profile_agents_resp, "Age")
agg = compute_similarity(aggregate_profile_agents_resp, "Aggregate")
ind = compute_similarity(indiv_profile_agents_resp, "Individual")
minimal = compute_similarity(minimal_agents_resp, "Minimal")
zeroshot = compute_similarity(zeroshot_agents_resp, "Zeroshot")


results = pd.concat([age, agg, ind, minimal, zeroshot], ignore_index=True)

model = smf.mixedlm(
    "Avg_Word_Length ~ C(Method, Treatment(reference='Zeroshot'))",
    data=results,
    groups=results["Question"]
)

result = model.fit()
print(result.summary())
