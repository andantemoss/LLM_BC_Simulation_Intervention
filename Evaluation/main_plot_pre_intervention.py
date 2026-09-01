######################################
# Pre-Intervention Plot for TVD and JSD
#######################################


import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

results = {
    
    "Gemma 4 E4B":{
        "Individual Profile": {
            "TVD": [0.1519, 0.1568, 0.1581, 0.1617, 0.1583],
            "JSD": [0.1686, 0.1724, 0.1761, 0.1784, 0.1747]
        },
        "Aggregate Profile": {
            "TVD": [0.1574, 0.1596, 0.1624, 0.1625, 0.1631],
            "JSD": [0.1744, 0.1757, 0.1793, 0.1785, 0.1791]
        },
        "Minimal Profile": {
            "TVD": [0.1756, 0.1759, 0.1835, 0.1873, 0.1751],
            "JSD": [0.194, 0.1948, 0.2008, 0.2047, 0.1936]
        },
        "Age-only Profile": {
            "TVD": [0.2345, 0.2395, 0.2293, 0.2471, 0.2339],
            "JSD": [0.2481, 0.2521, 0.243, 0.2612, 0.2479]
        },
        "Zero-shot": {
            "TVD": [0.3312, 0.3064, 0.3286, 0.3097, 0.308],
            "JSD": [0.3298, 0.3093, 0.3276, 0.3122, 0.3118]
        }
    },
    "Qwen3.5-9b": {
            "Individual Profile": {
                "TVD": [0.1396, 0.1396, 0.1263, 0.1417, 0.1356],
                "JSD": [0.149, 0.1456, 0.1344, 0.152, 0.1456],
            },
            "Aggregate Profile": {
                "TVD": [0.1392, 0.1405, 0.1409, 0.1451, 0.1456],
                "JSD": [0.1493, 0.1517, 0.1528, 0.1561, 0.158],
            },
            "Minimal Profile": {
                "TVD": [0.1196, 0.1319, 0.1261, 0.1218, 0.1176],
                "JSD": [0.1312, 0.1403, 0.135, 0.1318, 0.1276],
            },
            "Age-only Profile": {
                "TVD": [0.1242, 0.1217, 0.1232, 0.1196, 0.1219],
                "JSD": [0.1363, 0.1314, 0.1343, 0.1315, 0.134],
            },
            "Zero-shot": {
                "TVD": [0.1324, 0.1351, 0.1326, 0.1315, 0.1414],
                "JSD": [0.1401, 0.1429, 0.1395, 0.1396, 0.1487],
            },
        },
        # "Qwen3.5-9b": {
        #     "Individual Profile": {
        #         "TVD": [0.1382, 0.1346, 0.1347, 0.1355, 0.1339],
        #         "JSD": [0.1504, 0.1449, 0.1473, 0.1475, 0.1473],
        #     },
        #     "Aggregate Profile": {
        #         "TVD": [0.1146, 0.1151, 0.1096, 0.109, 0.1122],
        #         "JSD": [0.1301, 0.1294, 0.1238, 0.1238, 0.1295],
        #     },
        #     "Minimal Profile": {
        #         "TVD": [0.1076, 0.1151, 0.1202, 0.1104],
        #         "JSD": [0.1185, 0.1275, 0.1303, 0.1232],
        #     },
        #     "Age-only Profile": {
        #         "TVD": [0.1073, 0.1118, 0.1151, 0.1111, 0.1155],
        #         "JSD": [0.1179, 0.1231, 0.1252, 0.1208, 0.1263],
        #     },
        #     "Zero-shot": {
        #         "TVD": [0.1275, 0.1227, 0.1252, 0.1249, 0.1211],
        #         "JSD": [0.1402, 0.1357, 0.1388, 0.14, 0.1356],
        #     },
        # },
}

# ------------------------------------------------------------------
# Plot function
# ------------------------------------------------------------------

def plot_metric(results, metric="TVD", ci=95):

    models = list(results.keys())
    methods = list(results[models[0]].keys())

    colors = plt.cm.Set2.colors

    if metric == "JSD":
        baseline = 0.361
        upp_bound = 0.071
    elif metric == "TVD":
        baseline = 0.359
        upp_bound = 0.052

    fig, ax = plt.subplots(figsize=(10, 5))

    x_base = np.arange(len(models))

    # horizontal offsets for each method within a model
    offsets = np.linspace(-0.30, 0.30, len(methods))

    for color, method, offset in zip(colors, methods, offsets):

        for i, model in enumerate(models):

            values = np.asarray(results[model][method][metric])

            mean = values.mean()
            sd = values.std(ddof=1)
            se = sd / np.sqrt(len(values))
            err = 1.96 * se if ci == 95 else se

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
                x - 0.06,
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

    ax.set_ylim(0, math.ceil(baseline * 11) / 10)

    names = {"WD": "Normalised Wasserstein Distance\n(NWD)", "TVD": "Total Variation Distance\n(TVD)", "JSD": "Jensen Shannon Distance\n(JSD)"}
    ax.set_ylabel(names[metric], fontsize=14)
    # ax.set_xlabel("LLM Model", fontsize=14)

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
        label="Variation From Sampling (n=50)",
    )

    handles = method_handles + [baseline_handle, human_baseline_handle]
    ax.legend(handles=handles, frameon=True, ncol=3, loc='upper right', bbox_to_anchor=(1.02, 1.15))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------
# Example
# ------------------------------------------------------------------

plot_metric(results, metric="TVD")
plot_metric(results, metric="JSD")