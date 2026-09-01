# LLM Agents to answer questionaires

This repository contains the code used to simulate survey questionnaire responses using Large Language Model (LLM) agents. Agents are generated from demographic information, answer questionnaires, and the resulting response distributions are compared against human survey data.

## This repository contains:

code to support:
- agent generation 
- Pre- and post-intervention questionnaire simulations
- Prompt templates and agent-memory logic
- Evaluation scripts for reported metrics and figures
- Example (non-sensitive) input data and expected output structure

This repository does not include:

- Restricted participant-level or aggregated survey data inputs
- Question ground truth distributions are removed
- LLM Model binaries

> Note: This code is adapted from [the original repository by JS.Park et.al](https://github.com/StanfordHCI/genagents) at Stanford and heavily modified for our purposes.

This projects runs multiple LLMs locally through an OpenAI-compatible API (LMStudio, Ollama, llama.cpp, etc.).

<img src="https://lmstudio.ai/favicon.ico" height="16"> &nbsp; &nbsp;
<img src="https://ollama.com/public/hello.png" height="16"> &nbsp; &nbsp;
<img src="https://user-images.githubusercontent.com/229941/224846830-71002ab8-6c0d-49bc-bfcc-669618bbcdbe.png" height="16">
<!-- <br> -->

## Table of Contents
- [Quick Start Guide with UV](#quick-start)
- [Project Overview](#project-overview)
- [Main Experiments (Two-time point design)](#experiments-overview)
- [Types of (open) LLMs and how we configure them for this simulation](#llm-configuration)
- [Codebase Reference Guide](#codebase-reference-guide)
- [Step-by-step code walkthrough (rough)](#further-documentation)


## Quick Start

This repository uses **`uv`** (the pip replacement for Python) and a standard `pyproject.toml` file to manage dependencies and lock exact versions for reproducible runs.

If you don't have uv installed, follow installation instructions on [their website](https://docs.astral.sh/uv/getting-started/installation/)↗.

1. Git clone this repository.
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2. Navigate to the project folder in your terminal and run:

    ```bash
    uv sync
    ```
    This will:

    - create a virtual environment in the folder (`.venv`).
    - install all dependencies listed in `pyproject.toml` (like pandas, pytorch etc. etc.)
    - use the correct Python version specified by the project
    - Ohh, and UV automatically picks up the venv folder, when any command like `uv .....` is run inside the folder

3. Setup your Local LLM of choice. For [Ollama ↗](https://docs.ollama.com/quickstart#3-start-a-chat), [LM Studio ↗](https://lmstudio.ai/docs/app/basics)
    
    Ensure that the API endpoint for these LLMs are up and running. To test that the api is running, modify the API endpoint in `standalone_test.py` and run the script to see if it is working

4. Create your own settings file in
    ```bash
    simulation_engine/settings.py
    ```

    You make take reference from `settings.example.py`

5. Add your own simulation inputs. You can take reference from `01_[EXAMPLE]_MODEL_INPUTS/` folder.

    Simulation inputs include:
    - Questionnaires - Pre-Intervention & Post-Intervention (Example available at: `01_[EXAMPLE]_MODEL_INPUTS/pre_intervention_qns_example.csv`)
    - Aggregate data (Example available at: `01_[EXAMPLE]_MODEL_INPUTS/aggregated_demographics_example.csv`)
      - You can create agents with different granularity of data simply by creating separate CSVs with different types of aggregate data. In our scripts - `run_exp1.py` and `run_exp2.py`, we create multiple csvs i.e `minimal_demographics.csv`, `AGE_ONLY.csv` etc.

6. Run a simulation

    ```bash
    uv run query_aggregate_agents.py
    ```
    This runs an example survey simulation using the questionnaire configured in the project. You may need to find and replace the names of the csvs to point to the questionnaires / aggregate data files used by modifying the `csv_path` argument. 

    Alternatively, you can also run modify the scripts `uv run run_exp1.py` or `uv run run_exp2.py`, (experiment 1 or experiment 2). It was previously used to run the benchmarking comparisons for the research. 

## Project Overview:
A typical simulation consists of the following steps:

```
Demographic CSV (can be from Individual data, or aggregated metrics)
        │
        ▼
Generate synthetic agents (n=50, or some number)
        │
        ▼
Survey environment 
        │
        ▼
LLM answers questionnaire and provides the following format:

    {
        "Q": "<question>",
        "Reasoning": "<short sentence explaining the decisions made>"
        "ResponseDistribution": {
            <for EACH option in the question, include an entry "option_value": weight_out_of_100>
        },
        "Response": "Choose the most sensible answer",
    }
    
        │
        ▼
Parse JSON responses 
        │
        ▼
Aggregate responses 
        │
        ▼
Evaluation metrics
(Total Variation Distance, Jensen Shannon Distance, normalised Wasserstein Distance, etc.)
```
This can be summed up in the diagram below, which details the two main experiments:

![Experiment Setups](static_dir/Experiments.png)

## Experiment(s) Overview
The project consists of two primary survey experiments:

**Experiment 1: Pre-Intervention**
* **Questionnaire:** `01_[EXAMPLE]MODEL_INPUTS/pre_intervention_questions_v4.csv`
* **Agent Grounding Data (Aggregate Distributions):** 

**Experiment 2: Post-Intervention**
* **Questionnaire:** `01_MODEL_INPUTS/post_intervention_qns.csv`
* **Agent Grounding Data (Aggregate Distributions):**



## LLM Configuration

All model settings should be located in:
```
simulation_engine/settings.py
```
You can create a `simulation_engine/settings.py` by making a copy of `simulation_engine/settings.example.py` and updating it with your own configuration! 

There are a few categorization of models:
- __Embedding model__ – used for memory retrieval
- __Instruction models__ – These are optimized for following instructions and generating direct responses. 
    - Example: the `Qwen 4B 2507 Instruct`, falls into this category and _does not perform explicit reasoning ("thinking") by default_, speeding up its processing for survey questions. 
    - Instruction models may be __text-only__ or __multimodal__ (supporting both text and image inputs).
- __Reasoning models__ – Perform explicit reasoning (whether built-in CoT or some other method) before generating a response. 
    - Like instruction models, they may be text-only or multimodal. 
    - Some reasoning models also support disabling their reasoning mode (i.e., turning off "thinking"), although the mechanism may differ (need to google search to find).

Example:
```python
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"

# LLM_MODELS = "qwen/qwen3-4b-2507"

LLM_MODELS = [
    "qwen/qwen3-4b-2507", 
    "gemma-4-e2b-it-mlx", 
    "qwen3.5-9b-mlx", 
    "granite-3.3-8b-instruct", 
]
```
If multiple reasoning models are listed, each agent is instantiated with a randomly chosen model.

The code communicates with any __OpenAI-compatible API__. The repository currently uses __LMStudio__ because it supports MLX models on Apple Silicon (ARM based Macbooks like Macbook Pro M1 etc.), but `Ollama`, `llama.cpp`, or any compatible backend can also be used. Update: as of 13 Aug 2026, Ollama supports MLX models as well!


## Codebase Reference Guide
To get familiar with this codebase, here is a quick guide:

### in the root folder:
| File | Purpose |
|------|---------|
| `run_exp1.py` | Main entry file used to run benchmarking tests for pre-intervention survey (Experiment 1). |
| `run_exp2.py` | Main entry file used to run benchmarking tests for post-intervention survey (Experiment 2). |
| `query_aggregate_agents.py` | File contains utilities which aggregates response distributions, normalises them, and write the outputs to a csv and adds per-question distribution plots to a pdf. The `__main__` function contains example code to run an experiment. |
| `Individual_Data.csv` | CSV which contains a dataframe where each row is a survey respondent from the actual study. Used for generating individual-profile agents. **Not provided due to data restrictions**. |
| `standalone_test.py` | Standalone file which can be used to test whether the connection to the local LLM works |



#### `genagents/`

Contains the implementation of the generative agents.

| File | Purpose |
|------|---------|
| `genagents.py` | Main `GenerativeAgent` class. |
| `modules/interaction.py` | **One of the most important files.** Handles prompt construction, API calls, retries, parsing LLM responses, and converting raw outputs into structured survey responses. |
| `modules/memory_stream.py` | Stores agent memories and supports reflection for long-term behaviour. |

---

#### `simulation_engine/`

Shared utilities and configuration.

| File | Purpose |
|------|---------|
| `settings.py` | **Primary configuration file.** Change models, prompt templates, temperatures, and other runtime settings here. Make your own copy from `settings.example.py` |
| `gpt_structure.py` | Sends requests to the OpenAI-compatible API. Includes retry logic using `tenacity`. If you want to inspect the raw LLM responses, this is the file to modify. |
| `llm_json_parser.py` | Parses raw JSON output from the LLM and converts it into a json dictionary type. Also removed the use of keys "1" or "2" as model can sometimes forget to output these values. > 💡 In future work, a validation schema such as Pydantic may have made much more sense then writing our own parsing scripts. |
| `global_methods.py` | Shared helper functions used throughout the project. |
| `tests/` | The `tests/` folder contains unit tests for the file using the pytest module. You may run unittests via `uv run pytest` |

---

#### `environment/`

Defines environments that agents interact with.

| File | Purpose |
|------|---------|
| `survey/survey.py` | Manages agent experiments. Handles age-based breast cancer risk report interventions (text/visual), updates agent cognitive latent states, administers multi-threaded surveys, and exports structured CSV responses. |
| `interview/` | Supports conversational interviews. Included for completeness but not used! |

---

#### `agent_bank/`

Stores generated agent data.

| Folder | Purpose |
|--------|---------|
| `populations/css_agents/` | Generated survey agents used in current experiments. |
| `populations/gss_agents/` | Example agents from the original Stanford HAI codebase. |
| `populations/single_agent/` | Example single-agent data from the Stanford HAI original codebase. |

---

### Prompt Templates
Prompt templates are located in:
```
simulation_engine/prompt_template/generative_agent/interaction/
```
These templates define exactly how survey questions are presented to the LLM and specify the required output format. The main templates are stored in:
- `interaction/categorical_resp`
- `interaction/numerical_resp`
- `memory_stream/importance_score` 
- `memory_stream/reflection` 
- `memory_stream/latent_state.txt`

💡 **Tip:** To see which template is currently being used, look inside:
```
genagents/modules/interaction.py
```
Inspect the variable named `prompt_lib_file` inside the `run_gpt_generate_numerical_resp()` or `run_gpt_generate_categorical_resp()` functions.

### Inputs
All information regarding demographic csvs for grounding aggregate data agents, survey questionaires should be placed in a folder named:
```
01_MODEL_INPUTS/
```
Aggregate Distribution CSVs (not found in publicly released repository)
- `01_MODEL_INPUTS/NO_INFORMATION.csv` - no information other than column headers, for building zero-shot agents
- `01_MODEL_INPUTS/AGE_ONLY.csv` - contains only the age-distribution for building age-only agents
- `01_MODEL_INPUTS/minimal_demographics.csv` - contains the minimal-distribution for building minimal profile agents
- `01_MODEL_INPUTS/aggregated_demographics_baseline_only.csv` - csv for building aggregate profile agents (pre-intervention)
- `01_MODEL_INPUTS/aggregated_demographics_for_PostInterventionQuestionaire_v3.csv` - csv for building aggregate profile agents post-intervention


In our case, we have included a sample folder called `01_[EXAMPLE]_MODEL_INPUTS` which can be used as a reference for the types of files the folder may contain.


### Outputs
Survey results are written to:
```
02_MODEL_OUTPUTS/
```
Each experiment creates its own output directory containing response CSVs and evaluation metrics. This output folder can be modified in the scripts that generate outputs namely `run_exp1.py`, `run_exp2.py` and `query_aggregate_agents.py`

### Dependency files
| File | Purpose |
| :--- | :--- |
| **`pyproject.toml`** | Config file defining project metadata and dependency rules |
| **`uv.lock`** | UV Lockfile ensuring identical dependency versions |
| **`requirements.txt`** | Lists all required Python package dependencies |


### Evaluation
The python files used to evaluate results across multiple runs (i.e comparing Qwen vs Gemma model, comparing effect of temperature etc.) are stored in:
```
Evaluation/
```

As before, all scripts should be run from the root folder: i.e 
```
uv run Evaluation/main_plot_pre_intervention.py
```

| Main Files stored in `Evaluation/` | Purpose |
|--------|---------|
| `calculate_baselines.py` | Calculates the random baseline, resampling of 50, majority-voting baseline and split sample empirical baselines. |
| `plot_errors_by_demo_subgrp.py` | Reads in an output folder of run results and calculates the demographic subgroup errors using linear mixed model for each reference group. Holm Correction applied across all the chosen demographics |
| `main_plot_pre_intervention.py` | Plot the comparative graphs for both pre-intervention based on the types of agent used |
| `main_plot_post_intervention.py` | Plot the comparative graphs for both post-intervention based on the types of agent used |
| `word_length.py` | Compare the word lengths of reasonings of LLM Agents |
| `calc_reasoning_cosine_similarity.py` | Compare the cosine similarity of reasonings of LLM Agents |
| `reasoning_key_topics.py` | Topic Modelling to analyse the topics which emerge from LLM agent reasoning. Although this is placed in a python file, a `.ipynb` file might be easier to work with for testing! |
| `plot_errors_by_question_theme.py` | Create a heatmap that plots the errors by question theme. |
| `show_` `[pre/post]` `_intervention_response_dotplot.py` | Create dot plots for the mean response values over multiple runs for every single question for pre or post intervention |


These plotting files tend to read from outputs which are stored in the `02_MODEL_OUTPUTS/50_Agents_XXXXXXXXXXX` folder and you may need to changed to the output folder name that corresponds to your model runs in each individual evaluation file.


## Further Documentation:
- [`docs/architecture.md`](docs/architecture.md): Walkthrough of the code used to run an experiment
- [`docs/README_original.md`](docs/README_original.md): Original README from the upstream repository
- [`docs/reproducibility.md`](docs/reproducibility.md): LM Studio Settings and Documentation 