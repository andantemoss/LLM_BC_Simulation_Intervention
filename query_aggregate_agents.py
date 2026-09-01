from environment.survey.survey import Survey
from simulation_engine.settings import LIKERTQN_SINGULAR_PROMPT_TEMPLATE, NOMINALQN_SINGULAR_PROMPT_TEMPLATE, LLM_MODELS
from csv_agent_builder import create_agents_from_aggregated_csv, create_agents_from_individual_csv

# External libraries
from collections import Counter
from typing import Dict, List, Tuple, Literal, Any
import time
import math
from pprint import pprint
from colorama import Fore, Back, Style, init
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
from collections import Counter
import textwrap
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict # dictionary which can create new lists automatically

# plot distributions:
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from rapidfuzz import process, fuzz
import seaborn as sns
 
def load_questions_from_csv(
    csv_path: str,
    prompt_injection: str = "",
    numerical_output_constraint: str = "",
    categorical_output_constraint: str = "",
):
    """
    Returns:
        questions: Dict[str, Dict]
        ground_truths: Dict[str, Dict[str, int]]

    ground_truths format:
    {
        question_text: {
            "1": 123,
            "2": 456,
            ...
        }
    }
    """

    df = pd.read_csv(csv_path)

    df["include_instruction"] = (
        df["include_instruction"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    questions = {}
    ground_truths = {}

    for _, row in df.iterrows():
        original_question = str(row["question"]).strip()
        key = original_question

        q_type = str(row["type"]).strip().lower()

        if row["include_instruction"] and prompt_injection:
            key = f"{key}. {prompt_injection}"

        if q_type == "numerical" and numerical_output_constraint:
            key = f"{key}. {numerical_output_constraint}"
        elif q_type == "categorical" and categorical_output_constraint:
            key = f"{key}. {categorical_output_constraint}"

        options = [opt.strip() for opt in str(row["options"]).split(",")]
        questions[key] = {
            "type": q_type,
            "options": options,
        }

        gt_counts = [int(x.strip()) for x in str(row["ground_truth_counts"]).split(",")]
        ground_truths[key] = {
            option: count
            for option, count in zip(options, gt_counts)
        }

    return questions, ground_truths


def print_individual_responses(outputs: List[Dict], 
                               questions: Dict[str, List[str]],
                               filename: str="individual_responses",
                               verbose: bool=False):
    """
    Print out the individual responses by each agent.
    Can be very long if Verbose=True
    Otherwise, outputs the responses & reasoning to a csv.
    """
    df_indiv_responses = []
    for output in outputs:
        agent_pid = output.get("agent_pid", "unknown")
        agent_id = output.get("agent_id", "unknown")
        responses = output.get("responses", [])
        reasoning = output.get("reasonings", [])
        temperature = output.get("temperature", "unknown")
        model_used = output.get("model_used", "unknown")
        characteristics = output.get("characteristics", {})

        if verbose:
            print("Individual agent responses:\n")
            print(Fore.BLUE + f"Agent {agent_pid} ({agent_id})")
            print(Fore.BLUE + f"  Temperature: {temperature:.4f}" if isinstance(temperature, float) else f"  Temperature: {temperature}")

            if characteristics:
                print("  Characteristics:")
                for key, value in characteristics.items():
                    print(f"    {key}: {value}")
            print()

            for index, (question, answer) in enumerate(zip(questions.keys(), responses)):
                print(Fore.MAGENTA+f"  {question}\n    => {answer}")

                if reasoning:
                    print(f"  Reasoning: {reasoning[index]}")
            print()

        # Append to dataframe
        df_indiv_responses.extend([
            {
                "agent_pid": agent_pid,
                "agent_id": agent_id,
                "temperature": temperature,
                "model_used": model_used,
                "question": q,
                "answer": a,
                "reasoning": reasoning[i],
                **{f"_{k}": val for k, val in characteristics.items()}
            } for i, (q, a) in enumerate(zip(questions.keys(), responses))
        ])
    
    print(Back.YELLOW+"Writing responses to CSV")
    df = pd.DataFrame(df_indiv_responses)
    df.to_csv(f"{filename}.csv", index=False)



def aggregate_responses(
    outputs: List[Dict], questions: Dict[str, List[str]]
) -> Dict[str, Counter]:
    aggregate = {question: Counter() for question in questions.keys()}
    for output in outputs:
        responses = output.get("responses", [])
        for question, answer in zip(questions.keys(), responses):
            aggregate[question][str(answer)] += 1
    return aggregate


def _distribution_from_agent_answer(answer, options):
    """Convert a single categorical answer into a one-hot distribution."""
    return {opt: 1.0 if str(opt) == str(answer) else 0.0 for opt in options}


def safe_float(val):
    try:
        return float(val)
    except (ValueError, TypeError):
        # fallback for strings like 'not applicable', None, or other text
        print(f"Error: could not convert string to float: '{val}'")
        return 0.0
        
def _normalize_agent_distribution(agent_dist, options):
    """
    Normalize a raw distribution or raw weight map to sum to 1, keep option order
    values may be raw weights out of 100 and are converted back into probability distributions.
    """
    if agent_dist is None:
        return {opt: 0.0 for opt in options}

    if isinstance(agent_dist, dict):
        raw = {str(k): v for k, v in agent_dist.items()} 
        values = {
            str(opt): safe_float(raw.get(str(opt), 0.0))
            for opt in options
        }
    elif isinstance(agent_dist, list):
        if len(agent_dist) != len(options):
            raise ValueError(
                f"Distribution length {len(agent_dist)} does not match options length {len(options)}"
            )
        values = {opt: safe_float(agent_dist[i]) for i, opt in enumerate(options)}
    else:
        raise ValueError(f"Unsupported distribution type: {type(agent_dist)}")

    total = sum(values.values())
    if total <= 0:
        return {opt: 0.0 for opt in options}
    return {opt: prob / total for opt, prob in values.items()}

def aggregate_responses_as_distributions(
    outputs: List[Dict], questions: Dict[str, Dict]
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    Aggregate per-agent probability distributions for each question.

    Returns tuple
        - soft_aggregate: Dict mapping questions to averaged raw distributions.
        - hard_aggregate: Dict mapping questions to averaged majority vote distributions.
    """
    # Initialize trackers for both soft and hard voting
    soft_aggregate = {
        question: {opt: 0.0 for opt in data["options"]}
        for question, data in questions.items()
    }
    hard_aggregate = {
        question: {opt: 0.0 for opt in data["options"]}
        for question, data in questions.items()
    }
    agent_counts = {question: 0 for question in questions.keys()}

    for output in outputs:
        distributions = output.get("response_distributions") or output.get("response_distribution")
        responses = output.get("responses", [])

        for i, (question, q_data) in enumerate(questions.items()):
            options = q_data["options"]
            
            # Extract raw distribution for this question
            if distributions is not None and i < len(distributions):
                normalized = _normalize_agent_distribution(distributions[i], options)
            elif i < len(responses):
                normalized = _distribution_from_agent_answer(responses[i], options)
            else:
                continue  # Skip if agent is missing data for this question

            # aggregate (raw probabilities)
            for opt, prob in normalized.items():
                soft_aggregate[question][opt] += prob

            # aggregate majority vote ans
            if normalized:
                max_opt = max(normalized, key=normalized.get)
                hard_aggregate[question][max_opt] += 1.0

            agent_counts[question] += 1

    #  avg results into separate final dictionaries
    final_soft = {}
    final_hard = {}
    
    for question in questions.keys():
        n = max(agent_counts[question], 1)
        
        final_soft[question] = {opt: prob / n for opt, prob in soft_aggregate[question].items()}
        final_hard[question] = {opt: votes / n for opt, votes in hard_aggregate[question].items()}

    return final_soft, final_hard

## Calculate the Ground truth accuracy
def normalize_distribution(counter_or_dict, options):
    """
    Converts counts or raw distributions into probability vectors.
    Returns a list ordered by `options`.
    """
    def _parse_value(value):
        if value is None:
            return 0.0
        if isinstance(value, str):
            text = value.strip().replace("%", "")
            if text == "":
                return 0.0
            try:
                parsed = float(text)
            except ValueError:
                return 0.0
            return parsed / 100.0 if "%" in value else parsed
        if isinstance(value, (int, float)):
            return float(value)
        return 0.0

    def _key_normalize(key):
        if key is None:
            return ""
        return str(key).strip().casefold()

    if hasattr(counter_or_dict, "items"):
        raw = dict(counter_or_dict.items())
        canonical = {opt: _key_normalize(opt) for opt in options}
        reverse_map = {
            _key_normalize(k): k
            for k in raw.keys()
            if k is not None
        }

        values = {}
        for opt, canonical_opt in canonical.items():
            if opt in raw:
                values[opt] = _parse_value(raw[opt])
                continue
            matched_key = reverse_map.get(canonical_opt)
            if matched_key is not None:
                values[opt] = _parse_value(raw[matched_key])
            else:
                values[opt] = 0.0
    elif isinstance(counter_or_dict, list):
        if len(counter_or_dict) != len(options):
            raise ValueError(
                f"Distribution length {len(counter_or_dict)} does not match options length {len(options)}"
            )
        values = {opt: _parse_value(counter_or_dict[i]) for i, opt in enumerate(options)}
    else:
        # Unsupported structure; treat as all zeros.
        values = {opt: 0.0 for opt in options}

    total = sum(values.values())
    if total == 0:
        return [0.0 for _ in options]

    return [values[opt] / total for opt in options]


def total_variation_dist(p: List, q: List) -> float:
    return 0.5 * np.sum(np.abs(np.array(p)-np.array(q)))

def compute_distribution_metrics(
    soft_aggregate: Dict[str, Dict[str, float]],
    hard_aggregate: Dict[str, Dict[str, float]],
    ground_truths: Dict[str, Dict[str, int]],
    questions: Dict[str, Dict],
) -> Tuple[Dict, Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Computes distribution metrics for both soft and hard aggregates vs ground truth.
    Returns metric dictionary and overall metrics
    """
    results = {}

    metric_names = ['tvd', 'js', 'w_norm']
    metric_history = {metric: {'soft': [], 'hard': []} for metric in metric_names}
    
    for question, gt_distribution in ground_truths.items():        
        options = list(gt_distribution.keys())
        question_type = questions[question]["type"]

        distributions = {
            'gt': normalize_distribution(gt_distribution, options),
            'soft': normalize_distribution(soft_aggregate.get(question, {}), options),
            'hard': normalize_distribution(hard_aggregate.get(question, {}), options)
        }

        # Validation checks - REMOVED (to check if equal to 1??)
        gt_probs = distributions['gt']
        current_metrics = {'soft': {}, 'hard': {}}

        for mode in ['soft', 'hard']:
            pred_probs = distributions[mode]
            # calculate tvd
            tvd = total_variation_dist(gt_probs, pred_probs)
            # calculate jensen shannon dist
            js: np.float64 = jensenshannon(gt_probs, pred_probs, base=2)

            # wasserstein metrics (numerical only)
            if question_type == "numerical":
                positions = [float(opt) for opt in options]
                w_dist = wasserstein_distance(
                    u_values=positions,
                    v_values=positions,
                    u_weights=gt_probs,
                    v_weights=pred_probs,
                )
                w_norm = w_dist / (len(options) - 1) # normalised by k - 1
            else:
                w_dist, w_norm = None, None
            
            # metric for this qn
            current_metrics[mode] = {'tvd': tvd, 'js': js, 'w_norm': w_norm}

            for metric in metric_names:
                val = current_metrics[mode][metric]
                if val is not None:
                    metric_history[metric][mode].append(val)

        
        results[question] = {
            "question_type": question_type,
            "ground_truth_probs": dict(zip(options, gt_probs)),
            "soft_predicted_probs": dict(zip(options, distributions['soft'])),
            "hard_predicted_probs": dict(zip(options, distributions['hard'])),
            
            "soft_tvd": current_metrics['soft']['tvd'],
            "soft_jensen_shannon_dist": current_metrics['soft']['js'],
            "soft_wasserstein_norm_dist": current_metrics['soft']['w_norm'],

            "hard_tvd": current_metrics['hard']['tvd'],
            "hard_jensen_shannon_dist": current_metrics['hard']['js'],
            "hard_wasserstein_norm_dist": current_metrics['hard']['w_norm'],
        }

    def calc_avg(metric_key, default_fallback=0.0):
        return {
            mode: sum(metric_history[metric_key][mode]) / len(metric_history[metric_key][mode])
            if metric_history[metric_key][mode] else default_fallback
            for mode in ['soft', 'hard']
        }

    return (
        results, calc_avg('tvd', default_fallback=0.0), calc_avg('js', default_fallback=0.0), calc_avg('w_norm', default_fallback=None)
    )


def load_education_ground_truths(csv_paths):
    """Load agreement ground truth proportions from education CSVs"""
    ground_truths = {}
    for csv_path in csv_paths:
        if csv_path is None:
            continue
        df = pd.read_csv(csv_path)
        if "ground_truth_counts" not in df.columns or "options" not in df.columns:
            continue

        for _, row in df.iterrows():
            question = str(row["question"]).strip()
            options = [opt.strip() for opt in str(row["options"]).split(",")]
            counts = [int(x.strip()) for x in str(row["ground_truth_counts"]).split(",")]
            if len(options) != len(counts):
                continue
            if question not in ground_truths:
                ground_truths[question] = {
                    opt: count for opt, count in zip(options, counts)
                }
    return ground_truths


def aggregate_education_categories(education_outputs):
    """Aggregate Agree/Disagree counts from education training results."""
    aggregate = {}
    for row in education_outputs:
        question = row["question"]
        category = row.get("category", "Unknown")
        if category not in ["Agree", "Disagree"]:
            continue
        aggregate.setdefault(question, Counter())[category] += 1
    return aggregate


def compute_agreement_tvd(aggregate, ground_truths):
    """Compute Total Variational Dist for Agree/Disagree distributions."""
    results = {}
    tvd_values = []
    for question, gt_distribution in ground_truths.items():
        predicted_counter = aggregate.get(question, Counter())
        options = list(gt_distribution.keys())
        gt_probs = normalize_distribution(gt_distribution, options)
        pred_probs = normalize_distribution(predicted_counter, options)
        tvd = total_variation_dist(gt_probs, pred_probs)
        tvd_values.append(tvd)
        results[question] = {
            "tvd": tvd,
            "ground_truth_probs": {
                opt: prob for opt, prob in zip(options, gt_probs)
            },
            "predicted_probs": {
                opt: prob for opt, prob in zip(options, pred_probs)
            },
        }
    overall_tvd = sum(tvd_values) / len(tvd_values) if tvd_values else None
    return results, overall_tvd


def print_agreement_metrics(results:Dict, overall_tvd:float):
    """Print TVD metrics."""
    print(Fore.GREEN + "\n" + "=" * 100)
    print(Fore.GREEN + "EDUCATION AGREEMENT METRICS")
    print(Fore.GREEN + "=" * 100)
    for question, result in results.items():
        print(f"Question: {question}")
        print(f"  TVD (Agree/Disagree proportions): {result['tvd']:.4f}")
    if overall_tvd is not None:
        print(f"\nOVERALL TVD (Agree/Disagree proportions): {overall_tvd:.4f}")
    print("=" * 100)


def print_distribution_metrics(
    results: Dict, 
    # Overall metrics split into Dicts containing {"soft": float, "hard": float}
    overall_tvd: Dict[str, float], 
    overall_jsd: Dict[str, float], 
    overall_wasserstein_norm_dist: Dict[str, float], 
    file_name: str = "DistComparison",
    **summary_items: Any
):
    print(Fore.GREEN + "\n" + "=" * 100)
    print(Fore.GREEN + f"{'Comparing Surveys Results to Ground Truth':^100}")
    print(Fore.GREEN + "=" * 100)

    ################################################
    ### EXTRA VARIABLES TO LOG
    ################################################

    table_rows = []
    for name, value in summary_items.items():
        # Clean up for display
        display_name = name.replace("overall_", "").replace("_", " ").title()
        
        # Format as percentage if it looks like an accuracy float, otherwise print raw
        if isinstance(value, float) and value <= 1.0:
            val_str = f"{value * 100:.2f}%"
        else:
            val_str = str(value)
            
        table_rows.append(f"{display_name:<22} | {val_str}")

    # Build the block text string
    dynamic_summary_text = "    \n".join(table_rows)

    ###################################################
    ########### Actually log the metrics
    ###################################################

    metrics_rows = []
    with PdfPages(f"{file_name}.pdf") as pdf:
        # 1st page - overall summary
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")

        summary_text = f"""
Comparing Survey Results vs Ground Truth
---------------------------------------------------------
Metric                 | Aggregating Probs  | Arg Max Voting
---------------------------------------------------------
TVD                    | {overall_tvd['soft']:<15.4f} | {overall_tvd['hard']:.4f}
Jensen-Shannon Dist    | {overall_jsd['soft']:<15.4f} | {overall_jsd['hard']:.4f}
Wasserstein Norm Dist  | {overall_wasserstein_norm_dist['soft']:<15.4f} | {overall_wasserstein_norm_dist['hard']:.4f}
        """
        ax.text(0.05, 0.8, summary_text.strip(), va="top", fontsize=11, family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        # 2nd page
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.text(0.05, 0.9, dynamic_summary_text, va="top", fontsize=7, family="sans-serif", color="#0f4c81")
        pdf.savefig(fig)
        plt.close(fig)

        # 3rd page and beyond - Per-Question Distribution Metrics 
        for question, result in results.items():
            
            sns.set_theme(style="whitegrid",palette="Pastel1", context="paper",font_scale=1.1)

            plt.rcParams.update({
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#BBBBBB",
                "axes.linewidth": 0.8,
                "grid.color": "#DDDDDD",
                "grid.linestyle": "-",
                "grid.linewidth": 0.7,
                "legend.frameon": False,
                "figure.dpi": 200,
            })

            fig, ax = plt.subplots(figsize=(7, 4.5))
            
            options = list(result["ground_truth_probs"].keys())
            gt_vals = [result["ground_truth_probs"][o] for o in options]
            soft_vals = [result["soft_predicted_probs"][o] for o in options]
            hard_vals = [result["hard_predicted_probs"][o] for o in options]

            x = range(len(options))
            width = 0.25 
            palette = sns.color_palette("pastel", 3)

            ax.bar([i - width for i in x], gt_vals,
                width=width, label="Ground Truth",
                color=palette[0], edgecolor="white")

            ax.bar([i for i in x], soft_vals,
                width=width, label="Soft Probability Aggregation",
                color=palette[1], edgecolor="white")

            ax.bar([i + width for i in x], hard_vals,
                width=width, label="Raw Counts Aggregation",
                color=palette[2], edgecolor="white")

            ax.set_xticks(list(x))
            ax.set_xticklabels(options, rotation=45, ha="right")
            ax.set_ylim(0, 1)

            wrapped_question = "\n".join(textwrap.wrap(question, width=55))
            ax.set_title(wrapped_question, fontsize=10)
            ax.set_ylabel("Probability")
            ax.legend()

            # Compile text block for right margin of the chart
            metrics_text = (
                f"[SOFT STRATEGY]\n"
                f"TVD: {result['soft_tvd']:.4f}\n"
                f"JSD: {result['soft_jensen_shannon_dist']:.4f}\n"
            )
            if result.get("soft_wasserstein_norm_dist") is not None:
                metrics_text += f"W-NormDist:  {result['soft_wasserstein_norm_dist']:.4f}\n"
            
            metrics_text += (
                f"\n[HARD STRATEGY]\n"
                f"TVD: {result['hard_tvd']:.4f}\n"
                f"JSD: {result['hard_jensen_shannon_dist']:.4f}\n"
            )
            if result.get("hard_wasserstein_norm_dist") is not None:
                metrics_text += f"W-NormDist:  {result['hard_wasserstein_norm_dist']:.4f}"

            ax.text(1.05, 0.5, metrics_text, transform=ax.transAxes, fontsize=7, va="center", family="monospace")
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # Append Data for CSV Output
            metrics_rows.append({
                "Question": question,
                "Soft_TVD": result["soft_tvd"],
                "Soft_JSD": result["soft_jensen_shannon_dist"],
                "Soft_W_norm_dist": result.get("soft_wasserstein_norm_dist"),
                "Hard_TVD": result["hard_tvd"],
                "Hard_JSD": result["hard_jensen_shannon_dist"],
                "Hard_W_norm_dist": result.get("hard_wasserstein_norm_dist"),
                "Ground Truth Probs": result["ground_truth_probs"],
                "Soft Predicted Probs": result["soft_predicted_probs"],
                "Hard Predicted Probs": result["hard_predicted_probs"]
            })
            
            print(Fore.CYAN + f"\nQuestion: {question}")
            print(f"  {'Metric':<25} | {'Soft Voting':<12} | {'Hard Voting':<12}")
            print("  " + "-" * 57)
            print(f"  Total Variational Dis     | {result['soft_tvd']:<12.4f} | {result['hard_tvd']:.4f}")
            print(f"  JS Dist                   | {result['soft_jensen_shannon_dist']:<12.4f} | {result['hard_jensen_shannon_dist']:.4f}")

            if result.get("soft_wasserstein_norm_dist") is not None:
                print(f"  Wasserstein Norm Dist    | {result['soft_wasserstein_norm_dist']:<12.4f} | {result['hard_wasserstein_norm_dist']:.4f}")

            print("\n  Distribution Comparison Breakdown:")
            for option in result["ground_truth_probs"].keys():
                gt = result["ground_truth_probs"][option]
                s_pred = result["soft_predicted_probs"][option]
                h_pred = result["hard_predicted_probs"][option]
                print(f"    Option {option:<15}: {Fore.GREEN}GT={gt:.4f}  {Fore.BLUE}Soft={s_pred:.4f}  {Fore.YELLOW}Hard={h_pred:.4f}")

    # Write metrics frame to storage
    pd.DataFrame(metrics_rows).to_csv(f"{file_name}.csv", index=False)

    print("\n" + "=" * 100)
    print(Fore.GREEN + f"{'FINAL OVERALL SCORES SUMMARY':^100}")
    print("=" * 100)
    print(f"  {'Metric Name':<30} | {'Soft Voting Results':<22} | {'Hard Voting Results'}")
    print("  " + "-" * 80)
    print(f"  Overall TVD                    | {overall_tvd['soft']:<22.4f} | {overall_tvd['hard']:.4f}")
    print(f"  Overall JS Distance            | {overall_jsd['soft']:<22.4f} | {overall_jsd['hard']:.4f}")
    
    if overall_wasserstein_norm_dist.get("soft") is not None:
        print(f"  Overall Wasserstein Norm Dist  | {overall_wasserstein_norm_dist['soft']:<22.4f} | {overall_wasserstein_norm_dist['hard']:.4f}")
    else:
        print("  Wasserstein metrics are missing or skipped (likely due to categorical/non-numerical question space).")
    print("=" * 100 + "\n")


def random_baseline(results: dict) -> dict:
    tvds, jsds = [], []

    for question, result in results.items():
        options = list(result["ground_truth_probs"].keys())
        k        = len(options)
        gt_probs = [result["ground_truth_probs"][o] for o in options]
        uniform = np.full(k, 1 / k)

        tvds.append(0.5 * np.abs(gt_probs - uniform).sum())
        jsds.append(jensenshannon(gt_probs, uniform, base=2))

    print(f"Random Baseline | Mean TVD: {np.mean(tvds):.3f}; Mean JSD {np.mean(jsds):.3f}")

    return {
        "mean_tvd": np.mean(tvds),
        "mean_jsd": np.mean(jsds),
    }


if __name__ == "__main__":

    ##################
    # This provide example code to run the experiments
    ##################
    
    for i in range(0, 10):
        init(autoreset=True)

        print(Fore.GREEN + "=" * 100)
        print(Fore.GREEN + f"Iteration{i}")
        print(Fore.GREEN + "=" * 100)

        start_time = time.time()

        NUM_THREADS = 4 # number of threads, the more threads more efficient, but slower inference per thread
        NUM_AGENTS = 2
        SEED = i

        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_Gemma4e4b_RUN{i}_temp_0.6_example")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        #########################################################################
        #  Experiment 1: Using only demographics + 3 baseline questions to predict education questions
        # Uncomment and comment as necessary
        ###########################################################################
        
        ### =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/aggregated_demographics_baseline_only.csv",
            output_root="agent_bank/populations/csv_agents",
            n_agents=NUM_AGENTS,
            scratch_columns=None,
            memory_columns=None,
            exact_matching=True,
            seed=SEED,
        )
        
        print("Agent Registry")
        pprint(agent_registry, width=1)

        survey = Survey()
        survey.load_agents(agent_registry)

        questions, ground_truths = load_questions_from_csv(
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_riskpercep+edu_v2.csv"
        )

        outputs_pre_intervention = survey.survey(questions, num_threads=NUM_THREADS)    
        survey.save("environment/survey_run")

        print(Fore.YELLOW+"OUTPUTS PRE INTERVENION\n ")
        print(Fore.RESET)

        # DISPLAYING SURVEY OUTPUTS
        # aggregated_pre_intervention = aggregate_responses(outputs_pre_intervention, questions)
        agg_soft, agg_hard = aggregate_responses_as_distributions(outputs_pre_intervention, questions)

        (results, ov_tvd, ov_jsd, ov_w_dist) = compute_distribution_metrics(
            soft_aggregate=agg_soft,
            hard_aggregate=agg_hard,
            ground_truths=ground_truths,
            questions=questions,
        )
        print(Fore.RED + "\n" + "=" * 100)
        print(Fore.RED + "Pre-Intervention Question Predictions")
        print(Fore.RED + "=" * 100)
        print_individual_responses(outputs=outputs_pre_intervention, questions=questions, filename= OUTPUT_FOLDER / "Experiment_1_user_responses")
        # random_baseline(results=results)
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )
        
        #################################################################################
        # End of Experiment 1
        ##################################################################################
        

        #########################################################################
        #  Experiment 2: Using only demographics + risk baseline + education to predict post-intervention
        # Uncomment and comment as necessary
        ###########################################################################
        """
        # =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            # csv_path="01_MODEL_INPUTS/aggregated_demographics_baseline_education.csv",
            csv_path="01_MODEL_INPUTS/aggregated_demographics_baseline_education_edulevel.csv",
            # csv_path="01_MODEL_INPUTS/NOINFORMATION.csv",
            # output_root="agent_bank/populations/csv_agents",
            n_agents=NUM_AGENTS,
            scratch_columns=None,
            memory_columns=None,
            exact_matching=True,
            seed=SEED,
        )

        print("Agent Registry")
        pprint(agent_registry, width=1)

        survey = Survey()
        survey.load_agents(agent_registry)
        
        # Load questions from csv for pre-intervention survey
        # questions, ground_truths = load_questions_from_csv(
        #     csv_path="01_MODEL_INPUTS/pre_intervention_questions.csv"
        # )

        # outputs_pre_intervention = survey.survey(questions, num_threads=NUM_THREADS)    
        # survey.save("environment/survey_run")

        # # DISPLAYING PRE INTERVENTION SURVEY OUTPUTS
        # # aggregate responses for pre-intervention survey
        # agg_pre_intervention_soft, agg_pre_intervention_hard = aggregate_responses_as_distributions(outputs_pre_intervention, questions)
        
        # (results, ov_tvd, ov_jsd, ov_w_dist) = compute_distribution_metrics(
        #     soft_aggregate=agg_pre_intervention_soft,
        #     hard_aggregate=agg_pre_intervention_hard,
        #     ground_truths=ground_truths,
        #     questions=questions,
        # )
        # print(Fore.RED + "\n" + "=" * 100)
        # print(Fore.RED + "PRE INTERVENTION SURVEY OUTPUTS")
        # print(Fore.RED + "=" * 100)
        # print_individual_responses(outputs=outputs_pre_intervention, questions=questions, filename= OUTPUT_FOLDER / "Experiment2_Pre-Intervention_user_responses")
        # print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment2_Pre-Intervention-Comparison")

        # # ################ Intervention: Give agents their risk report ########
        # # ######### Change here depending on whether it is individual or aggregate
        survey.intervene_agents("01_MODEL_INPUTS/BC_Risk.csv",
                                visual=True,
                                num_threads=NUM_THREADS)
        # # # give the personal intervention - use BREATHE study 
        # survey.intervene_agents_indiv("Individual_Data.csv", 
        #                        agent_registry, 
        #                        study_id_column="study_id", 
        #                        age_field="Age",
        #                        risk_field="RISK.OUTPUT",
        #                        visual=True,
        #                        num_threads=4)

        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        print(Fore.RED+"Outputs post intervention", outputs_post_intervention)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)
        agg_post_intervention_soft, agg_post_intervention_hard = aggregate_responses_as_distributions(outputs_post_intervention, questions_final_report)
        print(agg_post_intervention_soft, agg_post_intervention_hard)
        (results, ov_tvd, ov_jsd, ov_w_dist) = compute_distribution_metrics(
            soft_aggregate=agg_post_intervention_soft,
            hard_aggregate=agg_post_intervention_hard,
            ground_truths=ground_truths_final_report,
            questions=questions_final_report,
        )

        print_individual_responses(outputs=outputs_post_intervention, questions=questions_final_report, filename=OUTPUT_FOLDER / "Experiment2_Post-Intervention_user_responses")
        # random_baseline(results=results)
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment2_Post-Intervention-Comparison",
                                    time_elapsed=f"{time.time() - start_time:.2f} sec",
                                    NUM_AGENTS=NUM_AGENTS)
        """
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")

