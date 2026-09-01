######################################
# Post-Intervention Plot for TVD and JSD
#######################################

import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

results = {
    "Gemma 4 E4B": {
        "Individual Profile": {
            "TVD": [0.1949, 0.2064, 0.191, 0.1897, 0.2006],
            "JSD": [0.2154, 0.2292, 0.2118, 0.2138, 0.2209],
            "WD": [0.0896, 0.1001, 0.0882, 0.0896, 0.0922],
        },
        "Aggregate Profile": {
            "TVD": [0.1922, 0.2064, 0.19, 0.2069, 0.1799],
            "JSD": [0.213, 0.2292, 0.2141, 0.2262, 0.2059],
            "WD": [0.093, 0.1001, 0.0892, 0.0963, 0.0854],
        },
        "Age-only": {
            "TVD": [0.2429, 0.2496, 0.2308, 0.2375, 0.2553],
            "JSD": [0.2682, 0.2742, 0.254, 0.265, 0.272],
            "WD": [0.1244, 0.1243, 0.1141, 0.122, 0.1267],
        },
        "Minimal Profile": {
            "TVD": [0.2447, 0.2646, 0.2576, 0.2392, 0.24],
            "JSD": [0.2642, 0.2848, 0.2779, 0.2612, 0.2639],
            "WD": [0.1218, 0.1341, 0.1272, 0.1182, 0.119],
        },
        "Zero-shot": {
            "TVD": [0.4995, 0.475],
            "JSD": [0.4713, 0.4498],
            "WD": [0.2251, 0.2187],
        },
    },


    "Qwen3.5-9b": {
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
        "Age-only": {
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
    plt.axhline(y=baseline, linestyle="--", linewidth=2, color="grey", label="Uniform Random Baseline")
    plt.axhline(y=upp_bound, linestyle="dotted", linewidth=2, color="grey", label="Variation from Sampling (n=50)")


    ax.set_ylim(0, math.ceil(baseline * 10) / 10)

    names = {"WD": "Normalised Wasserstein Distance\n (NWD)", "TVD": "Total Variation Distance (TVD)", "JSD": "Jensen Shannon Distance (JSD)"}
    ax.set_ylabel(names[metric], fontsize=14)
    ax.set_xlabel("Large Language Model", fontsize=14)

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
        label="Uniform Random Baseline",
    )
    human_baseline_handle = Line2D(
        [0], [0],
        color="grey",
        linestyle="dotted",
        lw=2,
        label="Variation from Sampling (n=50)",
    )

    handles = method_handles + [baseline_handle, human_baseline_handle]
    # ax.legend(handles=handles, frameon=True, ncol=3)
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