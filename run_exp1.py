from query_aggregate_agents import (
    aggregate_responses_as_distributions,
    compute_distribution_metrics,
    create_agents_from_aggregated_csv,
    create_agents_from_individual_csv,
    load_questions_from_csv,
    print_distribution_metrics,
    print_individual_responses,
)
from colorama import Fore, init
from simulation_engine.settings import LIKERTQN_SINGULAR_PROMPT_TEMPLATE, NOMINALQN_SINGULAR_PROMPT_TEMPLATE, LLM_MODELS, LLM_TEMPERATURE, LLM_MAX_TEMPERATURE, LLM_MIN_TEMPERATURE, VISION_LLM_MODEL
from environment.survey.survey import Survey
from pprint import pprint
from pathlib import Path
import time
import re
from traceback_with_variables import activate_by_import
import pickle


def make_safe_fname(filename: str) -> str:
    """
    Uses pathlib to create a valid path component.
    """
    safe_name = re.sub(r'[\\/*?:"<>|]', "_", filename)
    return safe_name.strip()

def run_experiment_1_aggregate_data(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)

        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_{LLM_model_id}_RUN{i}_aggdata_v3")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        ### =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/aggregated_demographics_baseline_only.csv",
            # csv_path="01_MODEL_INPUTS/NOINFORMATION.csv",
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
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_v4.csv"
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
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")

def run_experiment_1_individual_data(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)

        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_{LLM_model_id}_RUN{i}_indivdata_v3")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        pre_data = ["study_id", 
                    "Age", 
                    "ethnic",
                    "housing_type",
                    "marital_status",
                    "employment", 
                    "Have you smoked on a regular basis or more than a total of 100 cigarettes?",
                    "alcohol", "alcohol_times_a_yr",
                    "rate your overall health during the past week",
                    "rate your overall quality of life during the past week", 
                    "relative_breast_ca",
                    "profession", 
                    "highest_academic",
                    "Have you attended breast screening",
                    "If yes how often do you go or plan to go for screening",
                    "I believe in the importance of breast cancer screening",
        ]
        agent_registry = create_agents_from_individual_csv(
            "Individual_Data.csv",
            n_agents=NUM_AGENTS,
            scratch_columns=pre_data,
            seed=SEED,
            memory_columns=[],  
            columns_to_use=pre_data 
        )

        print("Agent Registry")
        pprint(agent_registry, width=1)

        survey = Survey()
        survey.load_agents(agent_registry)

        questions, ground_truths = load_questions_from_csv(
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_v4.csv"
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
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_1_zero_shot(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_{LLM_model_id}_RUN{i}_zeroshot_v3")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        ### =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/NO_INFORMATION.csv",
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
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_v4.csv"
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
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )

        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_1_age_only(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_{LLM_model_id}_RUN{i}_ageonly_v3")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        ### =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/AGE_ONLY.csv",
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
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_v4.csv"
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
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )

        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_1_minimal_profile(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP1_{LLM_model_id}_RUN{i}_minimalprofile_v3")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        ### =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/minimal_demographics.csv",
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
            csv_path="01_MODEL_INPUTS/pre_intervention_questions_v4.csv"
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
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment1_Comparison",
                                time_elapsed=f"{time.time() - start_time:.2f} sec",
                                NUM_AGENTS=NUM_AGENTS,
                                LLM_PROMPT_TEMPLATE_USED=prompt_template_used
                                )

        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")



if __name__ == "__main__":
    import traceback

    try:
        print("Starting run_experiment_1_aggregate_data...")
        run_experiment_1_aggregate_data(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_1_aggregate_data")
    except Exception as e:
        print(f"✗ run_experiment_1 aggregate_data failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_1_indiv only...")
        run_experiment_1_individual_data(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_1_indiv only...")
    except Exception as e:
        print(f"✗ run_experiment_1_indiv failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_1_zero shot...")
        run_experiment_1_zero_shot(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_1_zero shot")
    except Exception as e:
        print(f"✗ run_experiment_1 zero shot failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_1_age only...")
        run_experiment_1_age_only(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_1_age only...")
    except Exception as e:
        print(f"✗ run_experiment_1_age failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_1_minimal only...")
        run_experiment_1_minimal_profile(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_1_minimal only...")
    except Exception as e:
        print(f"✗ run_experiment_1_minimal failed: {e}")
        traceback.print_exc()

    