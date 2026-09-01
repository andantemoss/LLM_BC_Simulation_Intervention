## But how does the code actually work?

### Tracing the function calls

Suppose we run `run_exp2.py` and call:

```python
run_experiment_2_aggregate_data(
NUM_AGENTS=50,
NUM_THREADS=4,
maxtest_runs=3
)
```

This main function creates agents, delivers the intervention, administers the post-intervention survey, and evaluates the responses.

### Overall call structure

```text
run_experiment_2_aggregate_data()
│
├── create_agents_from_aggregated_csv()
│ └── load_aggregate_distribution()
│ └── generate_category_assignments()
│ └── GenerativeAgent()
│
├── Survey()
│ ├── load_agents()
│ ├── intervene_agents()
│ │ └── _intervention()
│ │ └── agent.remember()
│ │ └── self.memory_stream.remember()
│ │ ├──── generate_importance_score()
│ │ └──── self._add_node()
│ │
│ ├── survey()
│ │ └── _administer_to_agent()
│ │ └── agent.numerical_resp_sequential()
│ │ └── interaction.numerical_resp_sequential()
│ │ ├── _main_agent_desc()
│ │ │ └── memory_stream.retrieve()
│ │ └── run_gpt_generate_numerical_resp()
│ │ ├── create_prompt_input()
│ │ ├── _func_clean_up()
│ │ └── extract_first_json_dict()
│ │
│ └── save()
│
├── load_questions_from_csv()
├── aggregate_responses_as_distributions()
├── compute_distribution_metrics()
├── print_individual_responses()
└── print_distribution_metrics()
```

### top-level file (`run_exp1.py` or `run_exp2.py` )

#### `run_experiment_2_aggregate_data(NUM_AGENTS, NUM_THREADS, maxtest_runs)`

This is the main script for Experiment 2 using aggregate agent data. It loops over `maxtest_runs`, creates an output folder, and runs one experiment per seed.

The main parameters are:

- `NUM_AGENTS`: Number of agents generated per run.
- `NUM_THREADS`: Number of threads used for parallel processing.
- `maxtest_runs`: Number of experiment runs.

The functions in the next few sections are called directly or indirectly from this main script.

### Creating agents

#### `create_agents_from_aggregated_csv(...)` located in `csv_agent_builder.py`

The main file calls this function to create agents from aggregate demographic data. The input CSV contains four columns:

- `variable`: A demographic variable, such as age or ethnicity.
- `category`: A category within that variable, such as Malay or Chinese.
- `count`: The number of participants in that category.
- `percentage`: The proportion of participants in that category.

`create_agents_from_aggregated_csv()` then creates each agent with demographic data in `scratch` and an initially empty `memory`. For example:

```python
{
    "Age": 50,
    "Ethnicity": "Malay"
}
```

Finally, it returns an `agent_registry`:

```python
[
    {
        "agent_id": "5147b587",
        "population": "agent_bank/populations/csv_agents/5147b587-7c4f-4470-9a7c-6ae6f0522c83"
    },
    ...
]
```

We uses this registry to locate and load the agents.

Each demographic variable and its ground-truth probability distribution is loaded in the function. For each variable, it generates category assignments using:

```python
generate_category_assignments(
    categories=..., weights=..., n_agents=..., exact=False, seed=seed
)
```

- By default (`exact=False`), agents are assigned using `random.choices()` with the ground-truth probabilities as sampling weights. Each agent is sampled independently with replacement, so the resulting category counts may differ from the ground-truth proportions due to random sampling.
- When `exact=True`, the function instead uses `assign_exact_counts()`, first determines the required number of agents for each category based on the target proportions, then uses Stochastic Universal Sampling to assign the categories. This ensures that the final category counts follow the specified allocation. 
- This helper function assigns categories according to the proportions in `weights`.



### Initializing the survey

#### `survey = Survey()`

The main file initializes the `Survey` class, which manages the agents, interventions, and survey administration.

#### `survey.load_agents(agent_registry)`

The `Survey` instance uses the returned `agent_registry` to load the generated agents.


### Delivering the intervention

#### `survey.intervene_agents(csv_path, visual, num_threads)`

After loading the agents, the file calls `intervene_agents()` to deliver the breast cancer risk intervention.

The parameters control the intervention:

- `csv_path` identifies the CSV used to assign reports based on age-stratified risk distributions.
- `visual` selects either the visual PDF report or the hardcoded text version.
- `num_threads` controls parallel processing with multithreading. If more threads are used, multiple instances of the LLM Model will be called

#### Internal call chain

```text
survey.intervene_agents()
└── _intervention()
└── agent.remember()
└── self.memory_stream.remember()
├────── generate_importance_score()
└────── self._add_node()
```

For each agent, `_intervention()` presents the personalized text or visual risk report based on the age specified risk dsitribution. It then passes the report to `agent.remember()`.

`agent.remember()` delegates memory storage to `memory_stream.remember()`. This function calls `generate_importance_score()` to assign an importance score and summarize the memory.

The LLM uses the following prompt template or whatever prompt template previously specified in `settings.py`:

```text
simulation_engine/prompt_template/generative_agent/memory_stream/importance_score/singular_v1.txt
```

It returns output in this form:

```json
{
    "Item 1": {"importance": 80, "summary": "<detailed memory trace>" }
}
```

Next, `memory_stream.remember()` calls:

```python
_add_node(time_step, node_type, content, importance, pointer_id)
```

`_add_node()` creates a `ConceptNode`. Although a node can be an `observation` or `reflection`, the intervention is stored as a `observation`. In our case the distinction does not really matter.

The function then:
1. Appends the node to `self.seq_nodes`.
2. Registers it in `self.id_to_node`.
3. Stores its vector representation in `self.embeddings[content]`.
4. Saves the memory data in the agent's `memory_stream` folder.

> This functionality was directly taken from the parent repository and was not modified. Since only one intervention is given, it also does not affect the underlying memory mechanism of the agents (i.e things could change if there are multiple interventions at different time points etc.) 
>
> Each agent has a `memory_stream` object. When the agent is asked a question, the code creates an anchor from the question text. The memory stream is asked to retrieve the most relevant memory nodes for that anchor. Retrieved nodes are converted into an __agent description__ combining:
> - the agent’s self-description (containing demographics etc.)
> - the content of the returned memory nodes
> 
> This description is then passed into the LLM prompt as context for answering.

### Loading the survey questions

#### `load_questions_from_csv(csv_path)`

The main file calls this function after the intervention. It loads the post-intervention survey questions and their ground-truth response counts.

The returned `questions_final_report` is then passed to `survey.survey()`.


### Administering the survey

#### `survey.survey(questions_final_report, num_threads=NUM_THREADS)`

This function administers the post-intervention survey to all agents in parallel and returns their responses.

#### Internal call chain

```text
survey.survey()
└── _administer_to_agent()
└── agent.numerical_resp_sequential()
└── interaction.numerical_resp_sequential()
├── _main_agent_desc()
│ └── memory_stream.retrieve()
└── run_gpt_generate_numerical_resp()
├── create_prompt_input()
├── _func_clean_up()
└── extract_first_json_dict()
```

- `survey.survey()` iterates over the agents and calls `_administer_to_agent()` for each one. This function manages question answering for a single agent.

- For numerical questions, `_administer_to_agent()` calls `agent.numerical_resp_sequential(numerical_qs)`, while for categorical questions, the function `agent.categorical_resp_sequential()`

- The agent method delegates the task to `numerical_resp_sequential()` in `genagents/modules/interaction.py`


The functions `numerical_resp_sequential()` and `categorical_resp_sequential()` builds the question anchors, retrieves memories, constructs the prompt, and generates the responses.

__Constructing the agent description__

`_main_agent_desc(agent, anchor)` constructs the agent description used in the prompt. As part of this process, it retrieves relevant memories using:

```python
agent.memory_stream.retrieve(
    focal_points = [anchor], 
    time_step = 0, 
    n_count=120
)
```
Here, `n_count=120` sets the maximum number of memory nodes retrieved for the question anchor. Meanwhile, `focal_points` is the query sentence, where each elements of the list are the query sentences. Also, the `time_step` refers to the current time step - for our purposes, this does not matter, since we are retrieving one memory only.

The function then:
1. Scores the relevance of each memory.
2. Normalizes the scores to the `[0, 1]` range using `normalize_dict_floats()`.
3. Sorts the memory nodes by `last_retrieved`.
4. Returns the selected memory nodes.

The code combines the agent's self-description and retrieved memories into `agent_desc`.

#### Generating responses

`interaction.numerical_resp_sequential()` passes `agent_desc` to:

```python
run_gpt_generate_numerical_resp(
    agent_desc, questions, float_resp, prompt_version="1", gpt_version="GPT4o", verbose=False, temperature=None
)
```

The arguments configure the generation process:

- `questions` is a dictionary of questions containing question as a key and values with the options available.
- `float_resp` controls the expected answer format - can be either float or integer. By default, float is `False`
- `prompt_version` selects the prompt template. This is __deprecated__ since we specify separately in `settings.py`
- `gpt_version` selects the target model.
- `temperature` need not be changed here since it is also set in `settings.py`.

Within this function, `create_prompt_input()` formats the questions, ranges, agent description, and response type. After the LLM responds, `_func_clean_up()` and `extract_first_json_dict()` parse the raw JSON responses

The function returns:
- `responses`: Numerical answers
- `reasonings`: Agent rationale strings
- `response_distributions`: Predicted response distributions


### Saving the survey

#### `survey.save("environment/survey_run")`

After survey administration, this function saves the survey state and outputs.


### Aggregating and evaluating responses

#### `aggregate_responses_as_distributions(...)`

```python
aggregate_responses_as_distributions(
    outputs_post_intervention, questions_final_report
)
```

This function converts individual agent responses into aggregate response distributions.

#### `compute_distribution_metrics(...)`

```python
compute_distribution_metrics(soft_aggregate, hard_aggregate, ground_truths, questions)
```
This function compares the aggregate responses with the ground truth using:

- Total Variation Distance (TVD)
- Jensen-Shannon Distance (JSD)
- Normalized Wasserstein Distance (NWD)

### Writing the results

#### `print_individual_responses(...)`

This function writes individual agent responses to a file such as:

```text
Experiment2_Post-Intervention_user_responses.csv
```

#### `print_distribution_metrics(...)`

This function writes the summary metrics and statistics to an output file.



## Using a Generative Agent
You can have an agent remember, and reflect on its memories to form new insights.  [See `Readme_original.md`](Readme_original.md#memory-and-reflection) for more information about the memory and reflection system.

Basic Example:
```python
from genagents.genagents import GenerativeAgent

# Initialize a new agent
agent = GenerativeAgent()

# Update the agent's scratchpad with personal information
agent.update_scratch(
    {
        "first_name": "John",
        "last_name": "Doe",
        "age": 30,
        "occupation": "Software Engineer",
        "interests": ["reading", "hiking", "vibe coding"],
    }
)

questions = {"Do you enjoy outdoor activities?": ["Yes", "No", "Sometimes"]}

response = agent.categorical_resp(questions)
print(response["responses"])


questions = {"On a scale of 1 to 10, how much do you enjoy coding?": [1, 10]}

response = agent.numerical_resp(questions, float_resp=False)
print(response["responses"])

dialogue = [
    ("Interviewer", "Tell me about your favorite hobby."),
]

response = agent.utterance(dialogue)
print(response)

agent.remember(
    "Went for a hike in the mountains at Bukit Timah. Saw some new birds like the Javan Mynah.",
    time_step=1,
)

agent.reflect(anchor="outdoor activities", time_step=2)

dialogue = [
    ("Interviewer", "Where have you been to recently and what did you see?"),
]

response = agent.utterance(dialogue)
print(response)
```

