import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import pandas as pd
import textwrap

def create_post_intevention_heatmap(path):
    csv_files = [
        "01_MODEL_INPUTS/pre_intervention_questions_riskpercep+edu_v2.csv",
        "01_MODEL_INPUTS/post_intervention_qns.csv",
    ]

    # Read and combine all CSVs
    questions_df = pd.concat(
        [pd.read_csv(f) for f in csv_files],
        ignore_index=True
    )

    # Load all runs
    agg_dfs = []
    for i in range(0, 5):        
        df = pd.read_csv(path.format(i=i))
        df["Run"] = i
        agg_dfs.append(df)

    agg_result = pd.concat(
        agg_dfs,
        axis=0,
        ignore_index=True
    )

    # Calculate mean and SD across runs for each question
    agg_result_avg = agg_result.groupby("Question").agg(
        TVD_mean=("Soft_TVD", "mean"),
        TVD_sd=("Soft_TVD", "std"),
        JSD_mean=("Soft_JSD", "mean"),
        JSD_sd=("Soft_JSD", "std"),
        NWD_mean=("Soft_W_norm_dist", "mean"),
        NWD_sd=("Soft_W_norm_dist", "std"),
    ).reset_index()

    # Merge with question themes
    heatmap_df = pd.merge(
        agg_result_avg,
        questions_df,
        left_on="Question",
        right_on="question",
        how="left",
    )

    # Aggregate by Section_Type
    metric_df = heatmap_df.groupby("Section_Type")[["TVD_mean", "JSD_mean", "NWD_mean","TVD_sd", "JSD_sd", "NWD_sd"]].mean()

    # Sort rows by TVD mean
    metric_df = metric_df.sort_values("TVD_mean")

    # Rank based on mean performance
    rank_df = metric_df[["TVD_mean", "JSD_mean", "NWD_mean"]].rank(method="dense", ascending=True)

    # Rename columns for plotting
    rank_df.columns = ["TVD", "JSD", "NWD"]

    # Create annotation labels: mean +- SD
    annot_df = pd.DataFrame(index=metric_df.index)

    for metric in ["TVD", "JSD", "NWD"]:
        annot_df[metric] = metric_df[f"{metric}_mean"].round(3).astype(str)+ "±" + metric_df[f"{metric}_sd"].round(3).astype(str)

    # Wrap long labels
    metric_df.index = [
        "\n".join(textwrap.wrap(i, width=40))
        for i in metric_df.index
    ]

    rank_df.index = metric_df.index
    annot_df.index = metric_df.index

    # Plot
    sns.set_theme(style="white", context="paper")

    fig, ax = plt.subplots(figsize=(6, 5))

    dark_red_green = mcolors.LinearSegmentedColormap.from_list(
        "RedGreenNoWhite",
        ["#A2E1A6", "#FFEBAD", "#F28D8D"]
    )

    hm = sns.heatmap(
        rank_df,
        annot=annot_df,
        fmt="",
        cmap=dark_red_green,
        linewidths=1,
        linecolor="#F0F0F0",
        cbar=True,
        annot_kws={
            "fontsize": 10,
            "color": "#2C2C2C",
            "weight": "medium",
        }
    )

    # Labels
    ax.set_xlabel("")
    ax.set_ylabel("")

    sns.despine(left=True, bottom=True, top=True, right=True)

    plt.xticks(fontsize=11,weight="bold",color="#444444")

    plt.yticks(rotation=0,fontsize=10,color="#444444")

    # Color bar
    cbar = hm.collections[0].colorbar
    cbar.set_ticks([])

    cbar.set_label(
        "Relative Performance for Metric\n(Red = Worse, Green = Better)",
        rotation=270,
        labelpad=25,
        fontsize=10,
        color="#444444"
    )

    plt.tight_layout()
    plt.show()

def create_pre_intevention_heatmap(path):
    csv_files = [
        "01_MODEL_INPUTS/pre_intervention_questions_v4.csv",
        # "01_MODEL_INPUTS/post_intervention_qns.csv",
        # "01_MODEL_INPUTS/pre_intervention_questions_v4 for_plotting.csv",
        "01_MODEL_INPUTS/pre_intervention_questions_v3.csv",
        # "01_MODEL_INPUTS/pre_intervention_questions_riskpercep+edu_v2.csv",



    ]

    # Read and combine all CSVs
    questions_df = pd.concat(
        [pd.read_csv(f) for f in csv_files],
        ignore_index=True
    )

    agg_dfs = []
    for i in range(0, 5):
        df = pd.read_csv(path.format(i=i))
        df["Run"] = i
        agg_dfs.append(df)

    agg_result = pd.concat(agg_dfs, axis=0, ignore_index=True)

    # Calculate mean and SD across runs
    agg_result_avg = agg_result.groupby("Question").agg(
        TVD_mean=("Soft_TVD", "mean"),
        TVD_sd=("Soft_TVD", "std"),
        JSD_mean=("Soft_JSD", "mean"),
        JSD_sd=("Soft_JSD", "std"),
        WD_mean=("Soft_W_norm_dist", "mean"),
        WD_sd=("Soft_W_norm_dist", "std"),
    )

    # Merge with question themes
    heatmap_df = pd.merge(
        agg_result_avg,
        questions_df,
        left_on="Question",
        right_on="question",
        how="left",
    )

    metric_df = heatmap_df.groupby("Section_Type")[["TVD_mean", "JSD_mean", "TVD_sd", "JSD_sd"]].mean()
    # sort rows by TVD
    metric_df = metric_df.sort_values("TVD_mean")

    # Convert each metric into ranks using mean values
    rank_df = metric_df[["TVD_mean", "JSD_mean"]].rank(method="dense", ascending=True)

    rank_df.columns = ["TVD", "JSD"]

    # Wrap long labels
    metric_df.index = [
        "\n".join(textwrap.wrap(i, width=40))
        for i in metric_df.index
    ]
    rank_df.index = metric_df.index

    ## Plot
    sns.set_theme(style="white", context="paper")

    fig, ax = plt.subplots(figsize=(6,5))
    dark_red_green = mcolors.LinearSegmentedColormap.from_list(
        "RedGreenNoWhite", ["#A2E1A6", "#FFEBAD","#F28D8D"]
    )
    dark_red_green.set_under(color="#E0E0E0")

    annot_labels = pd.DataFrame(index=metric_df.index)

    for metric in ["TVD", "JSD"]:
        annot_labels[metric] = (
            metric_df[f"{metric}_mean"]
            .round(3)
            .astype(str)
            +
            "±"
            +
            metric_df[f"{metric}_sd"]
            .round(3)
            .astype(str)
        )

    annot_labels = annot_labels.fillna("N/A")

    hm = sns.heatmap(
        rank_df.fillna(-1),
        annot=annot_labels,
        fmt="",
        cmap=dark_red_green,
        vmin=1,
        linewidths=1,
        linecolor="#F0F0F0",
        cbar=True,
        annot_kws={
            "fontsize":11,
            "color":"#2C2C2C",
            "weight": "medium",
        }
    )

    # Labels
    ax.set_xlabel("")
    ax.set_ylabel("")
    sns.despine(left=True, bottom=True, top=True, right=True)
    plt.xticks(fontsize=11, weight="bold", color="#444444")
    plt.yticks(rotation=0, fontsize=10, color="#444444")

    # label the color bar
    cbar = hm.collections[0].colorbar
    cbar.set_ticks([])
    cbar.set_label(
        "Relative Performance for Metric\n(Red = Worse, Green=Better)",
        rotation=270,
        labelpad=25,
        fontsize=10,
        color="#444444"
    )

    plt.tight_layout()
    plt.show()
    # plt.tight_layout()
    # plt.savefig(
    #     f"pre_intervention_heatmap_.png",
    #     dpi=300,
    #     bbox_inches="tight"
    # )
    # plt.close()



# create_post_intevention_heatmap(path="02_MODEL_OUTPUTS/EXP2_Qwen_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_qwen3.5-9b-mlx_RUN{i}_aggdata_v2/Experiment2_Post-Intervention-Comparison.csv")
# create_post_intevention_heatmap(path="02_MODEL_OUTPUTS/EXP2_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP2_google_gemma-4-e4b_RUN{i}_aggdata_v2/Experiment2_Post-Intervention-Comparison.csv")

create_pre_intevention_heatmap(path="02_MODEL_OUTPUTS/EXP1_Gemma_Prompt_Template_Variant 1_temperature 0.6/50_Agents_EXP1_google_gemma-4-e4b_RUN{i}_aggdata_v2/Experiment1_Comparison.csv")
create_pre_intevention_heatmap(path="02_MODEL_OUTPUTS/EXP1_Qwen_Prompt_Template_Variant 1_temperature 0.6_redo/50_Agents_EXP1_qwen3.5-9b-mlx_RUN{i}_aggdata_v3/Experiment1_Comparison.csv")
# create_pre_intevention_heatmap(path="02_MODEL_OUTPUTS/EXP1_Qwen_Prompt_Template_Variant 1_temperature 0.6_redo/50_Agents_EXP1_qwen3.5-9b-mlx_RUN{i}_minimalprofile_v3/Experiment1_Comparison.csv")
