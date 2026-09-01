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
    "Temperature - 0.6": {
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


    "Temperature - 0.0": {
        "Individual Profile": {
            "TVD": [0.3191, 0.3236, 0.3027, 0.3133, 0.3223],
            "JSD": [0.3161, 0.3172, 0.2992, 0.3048, 0.3111],
            "WD": [0.1352, 0.1393, 0.1308, 0.132, 0.1323],
        },
        "Aggregate Profile": {
            "TVD": [0.2935, 0.298, 0.2952, 0.2982, 0.2989, 0.2937, 0.2952, 0.3022, 0.2949],
            "JSD": [0.2909, 0.2951, 0.2886, 0.2923, 0.2943, 0.2915, 0.2906, 0.2968, 0.2895],
            "WD": [0.119, 0.1222, 0.1165, 0.1193, 0.12, 0.1193, 0.1178, 0.122, 0.1169],
        },
        "Age-only Profile": {
            "TVD": [0.3086, 0.3137, 0.3023, 0.3079, 0.3066],
            "JSD": [0.3084, 0.3122, 0.3041, 0.3069, 0.3055],
            "WD": [0.1363, 0.1386, 0.1336, 0.1352, 0.1357],
        },
        "Minimal Profile": {
            "TVD": [0.2793, 0.2809, 0.2751, 0.2764, 0.2841],
            "JSD": [0.2864, 0.2876, 0.2837, 0.2845, 0.2912],
            "WD": [0.1198, 0.1201, 0.1193, 0.1191, 0.1227],
        },
        "Zero-shot": {
            "TVD": [0.4566, 0.4569, 0.4568, 0.4566, 0.4568],
            "JSD": [0.4471, 0.4477, 0.4474, 0.4473, 0.4474],
            "WD": [0.2215, 0.2216, 0.2216, 0.2214, 0.2215],
        },
    },
}

N_RUNS = 5
rows = []

for metric in ["TVD", "JSD", "WD"]:
    for grounding in results["Temperature - 0.6"]:

        v06 = np.array(
            results["Temperature - 0.6"][grounding][metric][:N_RUNS]
        )
        v00 = np.array(
            results["Temperature - 0.0"][grounding][metric][:N_RUNS]
        )

        # if len(v06) != N_RUNS or len(v00) != N_RUNS:
        #     print(f"Skipping {metric} / {grounding}: fewer than {N_RUNS} matched runs")
        #     continue

        delta = v00 - v06
        pct_change = (v00 - v06) / v00 * 100
        mean_pct_change = pct_change.mean()
        sd_pct_change = pct_change.std(ddof=1)


        rows.append({
            "Metric": metric,
            "Grounding": grounding,
            "N": N_RUNS,
            "Mean 0.6": v06.mean(),
            "Mean 0.0": v00.mean(),
            "Mean Δ": delta.mean(),
            "Mean Δ (Std Dev)": f"{delta.mean():.3f} ({delta.std(ddof=1):.3f})",
            "Percent change": f"{mean_pct_change:.2f} ({sd_pct_change:.2f})%",

            # "Median Δ": np.median(delta),
            # "SD Δ": delta.std(ddof=1),
            # "Min Δ": delta.min(),
            # "Max Δ": delta.max(),
            # "Mean |Δ|": np.abs(delta).mean(),
        })

summary = pd.DataFrame(rows)
print(summary.round(4).to_string(index=False))

def plot_metric(results, metric="WD"):
    """
    Plot the TVD plot + standard deviation
    """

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
    ax.set_xlabel("Temperature (Post-Intervention) - Qwen3.5-9b", fontsize=14)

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


plot_metric(results, metric="WD")
plot_metric(results, metric="TVD")
plot_metric(results, metric="JSD")