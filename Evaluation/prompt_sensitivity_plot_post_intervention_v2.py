######################################
# Post-Intervention Plot for TVD and JSD
#######################################

import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import pandas as pd
import pingouin as pg
from statsmodels.stats.multitest import multipletests

results: dict[str, dict[str, dict[str, list[float]]]] = {
    "Prompt Template (Variant 2)": {
        "Individual Profile": {
            "TVD": [0.2524, 0.2468, 0.2563, 0.2589, 0.2375],
            "JSD": [0.2676, 0.2632, 0.2722, 0.2711, 0.2535],
            "WD": [0.122, 0.1167, 0.1246, 0.1228, 0.1125],
        },
        "Aggregate Profile": {
            "TVD": [0.2711, 0.2687, 0.2661, 0.2791, 0.2712],
            "JSD": [0.2799, 0.275, 0.2706, 0.2875, 0.2808],
            "WD": [0.1251, 0.1227, 0.1167, 0.1286, 0.1234],
        },
        "Age-only Profile": {
            "TVD": [0.2794, 0.2752, 0.2721, 0.2762, 0.2761],
            "JSD": [0.284, 0.2801, 0.277, 0.2805, 0.2803],
            "WD": [0.124, 0.122, 0.1204, 0.1224, 0.1219, 0.12214],
        },
        "Minimal Profile": {
            "TVD": [0.2614, 0.2705, 0.2608, 0.2682, 0.2658],
            "JSD": [0.2687, 0.277, 0.2685, 0.2741, 0.2733],
            "WD": [0.1137, 0.1192, 0.1142, 0.1157, 0.1164],
        },
        "Zero-shot": {
            "TVD": [0.3731, 0.386, 0.3826, 0.3699, 0.3901],
            "JSD": [0.3684, 0.3779, 0.3752, 0.3606, 0.3786],
            "WD": [0.1704, 0.1791, 0.1756, 0.168, 0.1782],
        },
    },


    "Prompt Template (Default - Variant 1)": {
        "Individual Profile": {
            "TVD": [0.2531, 0.2467, 0.2527, 0.2479, 0.266, 0.2501, 0.2505],
            "JSD": [0.2668, 0.2677, 0.2747, 0.2667, 0.2873, 0.2684, 0.2713],
            "WD": [0.1227, 0.1046, 0.1089, 0.1065, 0.1145, 0.1063, 0.1085],
        },
        "Aggregate Profile": {
            "TVD": [0.2742, 0.2807, 0.2807, 0.2709, 0.2715],
            "JSD": [0.2872, 0.2931, 0.2933, 0.2814, 0.2822],
            "WD": [0.1179, 0.1209, 0.1207, 0.1141, 0.1144],
        },
        "Age-only Profile": {
            "TVD": [0.2868, 0.3022, 0.2582, 0.2872, 0.2911],
            "JSD": [0.3015, 0.3131, 0.2728, 0.2977, 0.3028],
            "WD": [0.1292, 0.1377, 0.1113, 0.1278, 0.1303],
        },
        "Minimal Profile": {
            "TVD": [0.2824, 0.2802, 0.2663, 0.2702, 0.2824],
            "JSD": [0.2943, 0.2953, 0.2808, 0.2829, 0.2975],
            "WD": [0.1229, 0.1233, 0.1137, 0.117, 0.1265],
        },
        "Zero-shot": {
            "TVD": [0.3898, 0.3942, 0.3951, 0.3964, 0.4027],
            "JSD": [0.3824, 0.384, 0.3852, 0.389, 0.3931],
            "WD": [0.1794, 0.179, 0.1807, 0.1839, 0.1848],
        },
    },
}

N_RUNS = 5
rows = []

for metric in ["TVD", "JSD", "WD"]:
    for grounding in results["Prompt Template (Default - Variant 1)"]:

        v1 = np.array(results["Prompt Template (Default - Variant 1)"][grounding][metric][:N_RUNS])
        v00 = np.array(results["Prompt Template (Variant 2)"][grounding][metric][:N_RUNS])
        zero_shot_variant1 = np.array(results["Prompt Template (Default - Variant 1)"]["Zero-shot"][metric][:N_RUNS])
        zero_shot_variant2 = np.array(results["Prompt Template (Variant 2)"]["Zero-shot"][metric][:N_RUNS])


        if len(v1) != N_RUNS or len(v00) != N_RUNS:
            print(f"Skipping {metric} / {grounding}: fewer than {N_RUNS} matched runs")
            continue

        delta = v00 - v1
        pct_change = (v00 - v1) / v1 * 100
        mean_pct_change = pct_change.mean()
        sd_pct_change = pct_change.std(ddof=1)

        rows.append({
            "Metric": metric,
            "Grounding": grounding,
            "N": N_RUNS,
            "Prompt Template Default": np.sum(v1 - zero_shot_variant1) / N_RUNS,
            "Prompt Template Adjusted": np.sum(v00 - zero_shot_variant2) / N_RUNS,
            "Mean Δ": f"{np.sum(v1 - zero_shot_variant1) / N_RUNS - np.sum(v00 - zero_shot_variant2)/N_RUNS :.3f}",

            # "Mean Δ": delta.mean(),
            # "Median Δ": np.median(delta),
            # "SD Δ": delta.std(ddof=1),
            # "Min Δ": delta.min(),
            # "Max Δ": delta.max(),
            # "Mean |Δ|": np.abs(delta).mean(),
        })

summary = pd.DataFrame(rows)
print(summary.round(4).to_string(index=False))


# ------------------------------------------------------------------
# Plot function
# ------------------------------------------------------------------

def plot_metric(results, metric="WD", ci=95):

    models = list(results.keys())
    methods = list(results[models[0]].keys())

    colors = plt.cm.Set2.colors

    if metric == "WD":
        baseline = 0.230
        upp_bound = 0.037
    elif metric == "JSD":
        baseline = 0.442
        upp_bound = 0.134
    elif metric == "TVD":
        baseline = 0.409
        upp_bound = 0.106

    fig, ax = plt.subplots(figsize=(10, 5))

    x_base = np.arange(len(models))

    # horizontal offsets for each method within a model
    offsets = np.linspace(-0.30, 0.30, len(methods))

    for color, method, offset in zip(colors, methods, offsets):

        for i, model in enumerate(models):

            values = np.asarray(results[model][method][metric])

            mean = values.mean()
            sd = values.std(ddof=1)
            # se = sd / np.sqrt(len(values))
            # err = 1.96 * se if ci == 95 else se

            x = x_base[i] + offset

            bar_width = 0.05
            # Confidence interval rectangle
            ax.fill_between(
                [x - bar_width, x + bar_width],
                [mean - sd, mean - sd],
                [mean + sd, mean + sd],
                color=color,
                alpha=0.20,
                linewidth=0,
            )

            # Mean horizontal line
            ax.hlines(
                mean,
                x - bar_width,
                x + bar_width,
                color=color,
                linewidth=3,
            )

            # Individual runs
            jitter = np.random.uniform(-0.03, 0.03, len(values))

            ax.scatter(
                np.full(len(values), x) + jitter,
                values,
                color=color,
                s=45,
                alpha=0.4,
                # edgecolor="black",
                # linewidth=0.4,
                zorder=3,
            )

            # --------------------------------------------------
            # Arrow + improvement annotation
            # --------------------------------------------------

            improvement = (baseline - mean) / baseline * 100

            ax.annotate(
                "",
                xy=(x, mean),
                xytext=(x, baseline),
                arrowprops={
                    "arrowstyle": "simple",
                    # linestyle="--",
                    "color": "grey",
                    "lw": 0.5,
                    "alpha": 0.8,
                },
            )

            ax.text(
                x - 0.07,
                (baseline + mean) / 2,
                f"{improvement:.1f}%",
                ha="center",
                va="center",
                fontsize=12,
                color="grey",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.8,
                    "pad": 0.2,
                },
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels(models, fontsize=13)
    plt.axhline(y=baseline, linestyle="--", linewidth=2, color="grey", label="Random Baseline")
    plt.axhline(y=upp_bound, linestyle="dotted", linewidth=2, color="grey", label="Human Upper Bound")


    ax.set_ylim(0, math.ceil(baseline * 10) / 10)

    names = {"WD": "Normalised Wasserstein Distance\n (NWD)", "TVD": "Total Variation Distance (TVD)", "JSD": "Jensen Shannon Distance (JSD)"}
    ax.set_ylabel(names[metric], fontsize=14)
    ax.set_xlabel("Prompt Template (Post-Intervention) - Qwen3.5-9b", fontsize=14)

    ax.grid(axis="y", alpha=0.3)

    # Legend
    method_handles = [
        Line2D([0], [0], color=c, lw=3, label=m)
        for c, m in zip(colors, methods)
    ]
    baseline_handle = Line2D(
        [0], [0],
        color="grey",
        linestyle="--",
        lw=2,
        label="Random Baseline",
    )
    human_baseline_handle = Line2D(
        [0], [0],
        color="grey",
        linestyle="dotted",
        lw=2,
        label="Human Upper Bound",
    )

    handles = method_handles + [baseline_handle, human_baseline_handle]
    ax.legend(handles=handles, frameon=True, ncol=3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------
# Example
# ------------------------------------------------------------------

plot_metric(results, metric="WD")
plot_metric(results, metric="TVD")
plot_metric(results, metric="JSD")