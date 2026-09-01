import os
import random
import uuid
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from genagents.genagents import GenerativeAgent
from simulation_engine.global_methods import create_folder_if_not_there
from colorama import Fore
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_AGENT_ROOT = "agent_bank/populations/csv_agents"


def load_aggregate_distribution(
    csv_path: str,
    variable_column: str = "variable",
    category_column: str = "category",
    count_column: str = "count",
    percentage_column: Optional[str] = "percentage",
) -> Dict[str, Dict[str, Sequence]]:
    """
    Load from CSV following: 
        variable,category,count,percentage
        ethnic,1,3474,76.89
        ethnic,2,495,10.96
        housing_type,1,537,11.89
    ...
    Returns a mapping of variable name to category distribution.
    """
    df = pd.read_csv(csv_path)
    for required_column in [variable_column, category_column, count_column]:
        if required_column not in df.columns:
            raise ValueError(f"Missing required column: {required_column}")

    distributions: Dict[str, Dict[str, Sequence]] = {}
    for variable, group in df.groupby(variable_column):
        categories = [str(x) for x in group[category_column].tolist()]
        counts = [float(x) for x in group[count_column].tolist()]
        total_count = sum(counts)
        if total_count <= 0:
            raise ValueError(f"Total count for variable '{variable}' must be positive")

        weights = [count / total_count for count in counts]
        percentages = None
        if percentage_column and percentage_column in group.columns:
            percentages = [float(x) for x in group[percentage_column].tolist()]

        distributions[variable] = {
            "categories": categories,
            "counts": counts,
            "weights": weights,
            "percentages": percentages,
        }

    return distributions

def assign_exact_counts(weights, n_agents):
    """
    Uses Stochastic Universal Sampling method
    """
    cumulative = []
    acc = 0
    for w in weights:
        acc += w
        cumulative.append(acc)
    
    counts = [0] * len(weights)
    step = 1 / n_agents
    pointer = random.random() * step  # choose random pt
    for _ in range(n_agents):
        for i, threshold in enumerate(cumulative):
            if pointer <= threshold:
                counts[i] += 1
                break
        pointer += step
    return counts



def generate_category_assignments(
    categories: Sequence[str],
    weights: Sequence[float],
    n_agents: int,
    exact: bool = False,
    seed: Optional[int] = None,
) -> List[str]:
    """
    Generate a list of demographic category assignments for agents
    """
    rnd = random.Random(seed)

    if exact:
        counts = assign_exact_counts(weights, n_agents)
        assignment = []
        for category, count in zip(categories, counts):
            assignment.extend([category] * count)
        rnd.shuffle(assignment)
        return assignment

    return rnd.choices(list(categories), weights=list(weights), k=n_agents)


def _create_single_agent(
    index,
    assignments,
    output_root,
    scratch_columns,
    demo_options,
    memory_columns,
    id_column_name,
):

    agent_id = str(uuid.uuid4())
    agent_folder = os.path.join(output_root, agent_id)
    create_folder_if_not_there(agent_folder)
    agent = GenerativeAgent()
    scratch_data = {}

    # scratch
    for col in (scratch_columns or demo_options):
        if col not in assignments:
            continue

        scratch_data[col] = assignments[col][index]

    if scratch_data:
        agent.update_scratch(scratch_data)

    # memory
    if memory_columns:
        for count, col in enumerate(memory_columns):
            if col not in assignments:
                continue

            agent.remember(
                f"{col}: {assignments[col][index]}",
                time_step=count
            )

    agent.save(agent_folder)

    return {
        "population": agent_folder,
        "agent_id": agent_id,
        "study_id": assignments[id_column_name][index],
    }

# Create Agents from the individual data CSV
def create_agents_from_individual_csv(
    csv_path: str,
    output_root: str = DEFAULT_AGENT_ROOT,
    n_agents: int = 100,
    scratch_columns: Optional[List[str]] = None,
    memory_columns: Optional[List[str]] = None,
    seed: Optional[int] = 1,
    columns_to_use: Optional[List[str]] = None,
    id_column_name: Optional[str] = "study_id",
) -> List[Dict[str, str]]:
    """
    the id_column_name should be in the list of columns_to_use
    """

    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    # Load individual-level CSV data
    df = pd.read_csv(csv_path)

    columns_to_check = ["RISK.OUTPUT"] # drop any rows where this col is missing
    df = df.dropna(subset=columns_to_check)
    
    # If no specific columns specified, use all columns
    if columns_to_use is None:
        columns_to_use = list(df.columns)
    
    # Filter to only requested columns
    df_filtered = df[columns_to_use].copy()
    df_filtered = df_filtered.fillna('Unknown')
    
    # If we have more data than needed, sample down
    if len(df_filtered) >= n_agents:
        df_sampled = df_filtered.sample(n=n_agents, random_state=seed).reset_index(drop=True)
    else:
        # If we have less data than needed, sample with replacement
        df_sampled = df_filtered.sample(n=n_agents, replace=True, random_state=seed).reset_index(drop=True)

    create_folder_if_not_there(output_root)
    
    registry: List[Dict[str, str]] = []
    demo_options = columns_to_use if columns_to_use else list(df_filtered.columns)
    assignments: Dict[str, List[str]] = {}
    for col in demo_options:
        if col in df_sampled.columns:
            assignments[col] = df_sampled[col].tolist()
        else:
            # Fallback for missing columns
            assignments[col] = ['Unknown'] * n_agents

    registry = []

    with ThreadPoolExecutor(max_workers=8) as executor:

        futures = [
            executor.submit(
                _create_single_agent,
                index,
                assignments,
                output_root,
                scratch_columns,
                demo_options,
                memory_columns,
                id_column_name,
            )
            for index in range(n_agents)
        ]

        for future in tqdm(as_completed(futures), total=n_agents, desc="Creating Agents"):
            registry.append(future.result())

    return registry



# create Agents from the aggregated data CSV 
def create_agents_from_aggregated_csv(
    csv_path: str,
    output_root: str = DEFAULT_AGENT_ROOT,
    n_agents: int = 100,
    scratch_columns: Optional[List[str]] = None,
    memory_columns: Optional[List[str]] = None,
    exact_matching: bool = False,
    seed: Optional[int] = 1,
    variable_column: str = "variable",
    category_column: str = "category",
    count_column: str = "count",
    percentage_column: Optional[str] = "percentage"
) -> List[Dict[str, str]]:
    
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    distributions = load_aggregate_distribution(
        csv_path,
        variable_column=variable_column,
        category_column=category_column,
        count_column=count_column,
        percentage_column=percentage_column,
    )
    # print(distributions)
    if scratch_columns is None:
        scratch_columns = list(distributions.keys())

    create_folder_if_not_there(output_root)
    registry: List[Dict[str, str]] = []
    
    print("Running Independent Sampling")
    assignments: Dict[str, List[str]] = {}
    for variable, distribution in distributions.items():
        assignments[variable] = generate_category_assignments(
            distribution["categories"],
            distribution["weights"],
            n_agents,
            exact=exact_matching,
            seed=seed
        )    
    # saving
    for index in range(n_agents):
        agent_id = str(uuid.uuid4())
        agent_folder = os.path.join(output_root, agent_id)
        create_folder_if_not_there(agent_folder)

        agent = GenerativeAgent()
        scratch_data: Dict[str, str] = {}

        for col in scratch_columns:
            if col not in assignments:
                continue
            scratch_data[col] = assignments[col][index]

        if scratch_data:
            agent.update_scratch(scratch_data)

        if memory_columns:
            for count, col in enumerate(memory_columns):
                if col not in scratch_data:
                    continue
                agent.remember(f"{col}: {scratch_data[col]}", time_step=count)

        agent.save(agent_folder)
        registry.append({"population": agent_folder, "agent_id": agent_id})

    return registry