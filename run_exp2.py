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

def run_experiment_2_aggregate_data(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)

        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_aggdata_temp03")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/aggregated_demographics_baseline_for_PostInterventionQuestionaire_v3.csv",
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
        
        # # ################ Intervention: Give agents their risk report ########
        survey.intervene_agents("01_MODEL_INPUTS/BC_Risk.csv",
                                visual=True,
                                num_threads=NUM_THREADS)

        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)
        with open(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_aggdata_temp03/intermediate_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "outputs_post_intervention": outputs_post_intervention,
                    "questions_final_report": questions_final_report,
                    "time_elapsed": f"{time.time() - start_time:.2f} sec",
                    "NUM_AGENTS": NUM_AGENTS,
                    "LLM_model_id" : LLM_model_id,
                    "VISION_LLM_MODEL":VISION_LLM_MODEL,
                    "LLM_MIN_TEMPERATURE":LLM_MIN_TEMPERATURE,
                    "LLM_MAX_TEMPERATURE":LLM_MAX_TEMPERATURE,
                    "prompt_template_used": prompt_template_used
                },
                f,
            )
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
                                    NUM_AGENTS=NUM_AGENTS,
                                    LLM_model_id = LLM_model_id,
                                    VISION_LLM_MODEL=VISION_LLM_MODEL,
                                    LLM_MIN_TEMPERATURE=LLM_MIN_TEMPERATURE,
                                    LLM_MAX_TEMPERATURE=LLM_MAX_TEMPERATURE,
                                    prompt_template_used = prompt_template_used)
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_2_zero_shot_age(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_zeroshot_age_temp03")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/AGE_ONLY.csv",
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
        
        # # ################ Intervention: Give agents their risk report ########
        survey.intervene_agents("01_MODEL_INPUTS/BC_Risk.csv",
                                visual=True,
                                num_threads=NUM_THREADS)

        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)
        with open(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_zeroshot_age_temp03/intermediate_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "outputs_post_intervention": outputs_post_intervention,
                    "questions_final_report": questions_final_report,
                    "time_elapsed": f"{time.time() - start_time:.2f} sec",
                    "NUM_AGENTS": NUM_AGENTS,
                    "LLM_model_id" : LLM_model_id,
                    "VISION_LLM_MODEL":VISION_LLM_MODEL,
                    "LLM_MIN_TEMPERATURE":LLM_MIN_TEMPERATURE,
                    "LLM_MAX_TEMPERATURE":LLM_MAX_TEMPERATURE,
                    "prompt_template_used": prompt_template_used
                },
                f,
            )
        agg_post_intervention_soft, agg_post_intervention_hard = aggregate_responses_as_distributions(outputs_post_intervention, questions_final_report)
        print(agg_post_intervention_soft, agg_post_intervention_hard)
        (results, ov_tvd, ov_jsd, ov_w_dist) = compute_distribution_metrics(
            soft_aggregate=agg_post_intervention_soft,
            hard_aggregate=agg_post_intervention_hard,
            ground_truths=ground_truths_final_report,
            questions=questions_final_report,
        )

        print_individual_responses(outputs=outputs_post_intervention, questions=questions_final_report, filename=OUTPUT_FOLDER / "Experiment2_Post-Intervention_user_responses")
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment2_Post-Intervention-Comparison",
                                    time_elapsed=f"{time.time() - start_time:.2f} sec",
                                    NUM_AGENTS=NUM_AGENTS,
                                    LLM_model_id = LLM_model_id,
                                    VISION_LLM_MODEL=VISION_LLM_MODEL,
                                    LLM_MIN_TEMPERATURE=LLM_MIN_TEMPERATURE,
                                    LLM_MAX_TEMPERATURE=LLM_MAX_TEMPERATURE,
                                    prompt_template_used = prompt_template_used)
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_2_zero_shot(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_zeroshot_temp03")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/NO_INFORMATION.csv",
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
        
        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)
        # Save intermediate outputs
        with open(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_zeroshot_temp03/intermediate_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "outputs_post_intervention": outputs_post_intervention,
                    "questions_final_report": questions_final_report,
                    "time_elapsed": f"{time.time() - start_time:.2f} sec",
                    "NUM_AGENTS": NUM_AGENTS,
                    "LLM_model_id" : LLM_model_id,
                    "VISION_LLM_MODEL":VISION_LLM_MODEL,
                    "LLM_MIN_TEMPERATURE":LLM_MIN_TEMPERATURE,
                    "LLM_MAX_TEMPERATURE":LLM_MAX_TEMPERATURE,
                    "prompt_template_used": prompt_template_used
                },
                f,
            )
        agg_post_intervention_soft, agg_post_intervention_hard = aggregate_responses_as_distributions(outputs_post_intervention, questions_final_report)
        print(agg_post_intervention_soft, agg_post_intervention_hard)
        (results, ov_tvd, ov_jsd, ov_w_dist) = compute_distribution_metrics(
            soft_aggregate=agg_post_intervention_soft,
            hard_aggregate=agg_post_intervention_hard,
            ground_truths=ground_truths_final_report,
            questions=questions_final_report,
        )

        print_individual_responses(outputs=outputs_post_intervention, questions=questions_final_report, filename=OUTPUT_FOLDER / "Experiment2_Post-Intervention_user_responses")
        print_distribution_metrics(results, ov_tvd, ov_jsd, ov_w_dist, file_name=OUTPUT_FOLDER / "Experiment2_Post-Intervention-Comparison",
                                    time_elapsed=f"{time.time() - start_time:.2f} sec",
                                    NUM_AGENTS=NUM_AGENTS,
                                    LLM_model_id = LLM_model_id,
                                    VISION_LLM_MODEL=VISION_LLM_MODEL,
                                    LLM_MIN_TEMPERATURE=LLM_MIN_TEMPERATURE,
                                    LLM_MAX_TEMPERATURE=LLM_MAX_TEMPERATURE,
                                    prompt_template_used = prompt_template_used)
        
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


def run_experiment_2_individual(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)
        
        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_indiv_temp03")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        pre_data = ["study_id", 
                    "marital_status",
                    "ethnic",
                    "housing_type",
                    "employment", 
                    "Have you smoked on a regular basis or more than a total of 100 cigarettes?",
                    "Age", 
                    "alcohol_times_a_yr",
                    "relative_breast_ca",
                    "profession", 
                    "Have you attended breast screening",
                    "If yes how often do you go or plan to go for screening",
                    "I believe in the importance of breast cancer screening",
                    "What do you think is your chance of getting breast cancer",
                    "Would you say you agree that there is not much you can do to lower your chances of getting breast cancer",
                    "Would you say you agree that there is not much you can do to lower your chances of dying from breast cancer",
                    "I do not have any family history of breast cancer therefore I will not get breast cancer",
                    "I am still young therefore I will not get breast cancer",
                    "I have given birth therefore I will not get breast cancer",
                    "I have breastfed therefore I will not get breast cancer",
                    "I can prevent myself from getting breast cancer by eating healthily exercising not drinking alcohol and not smoking",
                    "If breast cancer is detected early chances of surviving is high",
                    "Breast cancer screening is embarrassing",
                    "Breast cancer screening is expensive",
                    "Mammogram can trigger cancer cells to grow",
                    "highest_academic",
                    # "I am still young therefore I do not need to screen for breast cancer",
                    # "rate your overall health during the past week",
                    # "rate your overall quality of life during the past week", 
                    # "It is inconvenient for me to go for a mammogram",
                    # "I must have symptoms first before I decide to go for mammogram",
                    # "I rather go for breast ultrasound because mammogram is painful"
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
        
        # # ################ Intervention: Give agents their risk report ########
        survey.intervene_agents_indiv("Individual_Data.csv", 
                               agent_registry, 
                               study_id_column="study_id", 
                               age_field="Age",
                               risk_field="RISK.OUTPUT",
                               visual=True,
                               num_threads=4)

        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)

        # Save intermediate outputs
        with open(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_indiv_temp03/intermediate_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "outputs_post_intervention": outputs_post_intervention,
                    "questions_final_report": questions_final_report,
                    "time_elapsed": f"{time.time() - start_time:.2f} sec",
                    "NUM_AGENTS": NUM_AGENTS,
                    "LLM_model_id" : LLM_model_id,
                    "VISION_LLM_MODEL":VISION_LLM_MODEL,
                    "LLM_MIN_TEMPERATURE":LLM_MIN_TEMPERATURE,
                    "LLM_MAX_TEMPERATURE":LLM_MAX_TEMPERATURE,
                    "prompt_template_used": prompt_template_used
                },
                f,
            )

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
                                    NUM_AGENTS=NUM_AGENTS,
                                    LLM_model_id = LLM_model_id,
                                    VISION_LLM_MODEL=VISION_LLM_MODEL,
                                    LLM_MIN_TEMPERATURE=LLM_MIN_TEMPERATURE,
                                    LLM_MAX_TEMPERATURE=LLM_MAX_TEMPERATURE,
                                    prompt_template_used = prompt_template_used)
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")



def run_experiment_2_minimal_demographics(NUM_AGENTS = 50, NUM_THREADS=4, run_start=0, run_max = 10):
    for i in range(run_start, run_max):
        init(autoreset=True)

        print(Fore.GREEN + ">" * 100)
        print(Fore.GREEN + f"   Iteration {i} out of {run_max}")
        print(Fore.GREEN + ">" * 100)

        start_time = time.time()
        
        SEED = i
        LLM_model_id = make_safe_fname("_".join(m for m in LLM_MODELS))
        OUTPUT_FOLDER = Path(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_minimaldemographics_temp03")
        if not OUTPUT_FOLDER.exists():
            OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE
        with open(prompt_lib_file, "r") as file:
            prompt_template_used = file.read()

        # =========== Using Aggregate Data ==============
        agent_registry = create_agents_from_aggregated_csv(
            csv_path="01_MODEL_INPUTS/minimal_demographics.csv",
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
        
        # # ################ Intervention: Give agents their risk report ########
        survey.intervene_agents("01_MODEL_INPUTS/BC_Risk.csv",
                                visual=True,
                                num_threads=NUM_THREADS)

        # # Load questions from csv for post-intervention survey
        questions_final_report, ground_truths_final_report = load_questions_from_csv(csv_path="01_MODEL_INPUTS/post_intervention_qns.csv")
        outputs_post_intervention = survey.survey(questions_final_report, num_threads=NUM_THREADS)
        # save all outputs
        survey.save("environment/survey_run")

        # DISPLAYING POST-INTERVENTION SURVEY OUTPUTS
        # aggregate responses for post-intervention survey
        print(Fore.GREEN + "\n" + "=" * 100)
        print(Fore.GREEN + "Post INTERVENTION SURVEY OUTPUTS")
        print(Fore.GREEN + "=" * 100)
        with open(f"02_MODEL_OUTPUTS/{NUM_AGENTS}_Agents_EXP2_{LLM_model_id}_RUN{i}_minimaldemographics_temp03/intermediate_results.pkl", "wb") as f:
            pickle.dump(
                {
                    "outputs_post_intervention": outputs_post_intervention,
                    "questions_final_report": questions_final_report,
                    "time_elapsed": f"{time.time() - start_time:.2f} sec",
                    "NUM_AGENTS": NUM_AGENTS,
                    "LLM_model_id" : LLM_model_id,
                    "VISION_LLM_MODEL":VISION_LLM_MODEL,
                    "LLM_MIN_TEMPERATURE":LLM_MIN_TEMPERATURE,
                    "LLM_MAX_TEMPERATURE":LLM_MAX_TEMPERATURE,
                    "prompt_template_used": prompt_template_used
                },
                f,
            )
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
                                    NUM_AGENTS=NUM_AGENTS,
                                    LLM_model_id = LLM_model_id,
                                    VISION_LLM_MODEL=VISION_LLM_MODEL,
                                    LLM_MIN_TEMPERATURE=LLM_MIN_TEMPERATURE,
                                    LLM_MAX_TEMPERATURE=LLM_MAX_TEMPERATURE,
                                    prompt_template_used = prompt_template_used)
        
        #################################################
        ###### End of All Experiments
        #################################################
        
        end_time = time.time()
        print(f"\nFinal Cumulative execution time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    # run_experiment_2_individual(NUM_AGENTS=1, run_start=22, run_max=23)

    import traceback

    try:
        print("Starting run_experiment_2_aggregate_data...")
        run_experiment_2_aggregate_data(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_2_aggregate_data")
    except Exception as e:
        print(f"✗ run_experiment_2_aggregate_data failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_2_individual...")
        run_experiment_2_individual(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_2_individual")
    except Exception as e:
        print(f"✗ run_experiment_2_individual failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_2_zero_shot_age...")
        run_experiment_2_zero_shot_age(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_2_zero_shot_age")
    except Exception as e:
        print(f"✗ run_experiment_2_zero_shot_age failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_2_zero_shot...")
        run_experiment_2_zero_shot(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_2_zero_shot")
    except Exception as e:
        print(f"✗ run_experiment_2_zero_shot failed: {e}")
        traceback.print_exc()

    try:
        print("Starting run_experiment_2_ ...")
        run_experiment_2_minimal_demographics(NUM_AGENTS=50, run_start=0, run_max=5)
        print("✓ Finished run_experiment_2_zero_shot")
    except Exception as e:
        print(f"✗ run_experiment_2_ failed: {e}")
        traceback.print_exc()

