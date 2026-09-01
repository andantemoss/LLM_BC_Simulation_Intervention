import os
import pandas as pd

# added as_completed to check when complete
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm
import enlighten
import tempfile

# pdf reader
import fitz

from simulation_engine.settings import *
from simulation_engine.global_methods import *
from environment.environment import Environment
from genagents.genagents import GenerativeAgent
import json

class Survey(Environment):
    def __init__(self, saved_dir=None):
        super().__init__("survey", saved_dir)
        if not saved_dir:
            self.responses = pd.DataFrame(columns=["agent_pid"])

    def _load_responses(self, responses_path):
        responses_path = os.path.join(responses_path, "responses.csv")

        if os.path.exists(responses_path):
            self.responses = pd.read_csv(responses_path)
            print(f"Loaded responses from {responses_path}")
        else:
            print(f"Responses file not found at {responses_path}")

    def _package_responses(self):
        if self.responses.empty:
            print("No responses to package.")
            return []

        columns = ["agent_pid"] + [
            col for col in self.responses.columns if col != "agent_pid"
        ]
        return [self.responses.columns.tolist()] + self.responses[
            columns
        ].values.tolist()

    def _save_responses(self, save_dir, packaged_responses):
        write_list_of_list_to_csv(
            packaged_responses, os.path.join(save_dir, "responses.csv")
        )

    def _load_education_csv(self, csv_path):
        """
        Load an education CSV and return structured rows.
        No longer in use as of Jul 16 2026 due to high computational requirements
        """
        df = pd.read_csv(csv_path)
        required_columns = ["question", "Agree", "Disagree"]
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"Education CSV missing required columns: {', '.join(missing)}"
            )

        education_rows = []
        for _, row in df.iterrows():
            question = str(row["question"]).strip()
            agree = str(row["Agree"]).strip()
            disagree = str(row["Disagree"]).strip()

            ground_truth_counts = None
            if "ground_truth_counts" in df.columns:
                ground_truth_counts = [
                    x.strip() for x in str(row["ground_truth_counts"]).split(",")
                ]

            options = None
            if "options" in df.columns:
                options = [
                    opt.strip() for opt in str(row["options"]).split(",")
                ]

            education_rows.append(
                {
                    "question": question,
                    "agree": agree,
                    "disagree": disagree,
                    "ground_truth_counts": ground_truth_counts,
                    "options": options,
                }
            )
        return education_rows

    def _classify_education_response(self, response, row):
        """
        Classify a single education response into Agree/Disagree.
        No longer in use as of Jul 16 2026 due to high computational requirements
        """
        if response is None:
            return "Unknown"

        normalized = str(response).strip().lower()
        agree_text = row["agree"].strip().lower()
        disagree_text = row["disagree"].strip().lower()

        if normalized == "agree" or normalized == agree_text:
            return "Agree"
        if normalized == "disagree" or normalized == disagree_text:
            return "Disagree"
        if "agree" in normalized and "disagree" not in normalized:
            return "Agree"
        if "disagree" in normalized:
            return "Disagree"

        return "Unknown"

    def _educate_agent(self, agent_pid, education_rows, age_category):
        """
        Teach a single agent by adding education content to memory. 
        No longer in use as of Jul 16 2026 due to high computational requirements
        """
        population = self.agent_registry[agent_pid]["population"]
        agent_id = self.agent_registry[agent_pid]["agent_id"]
        agent = GenerativeAgent(population, agent_id)
        education_results = []

        for idx, row in enumerate(tqdm(education_rows, desc=f"Educating Agent {agent_pid}", leave=False)):
            question = row["question"]
            options = row.get("options") or ["Agree", "Disagree"]
            if not options:
                options = ["Agree", "Disagree"]

            # Ask the agent the education question once and store only the branch it follows.
            response = agent.categorical_resp_sequential({question: options})
            agent_choice = None
            if response and "responses" in response:
                agent_choice = response["responses"][0]

            category = self._classify_education_response(agent_choice, row)
            if category == "Agree":
                interviewer_text = row["agree"]
            elif category == "Disagree":
                interviewer_text = row["disagree"]
            else:
                interviewer_text = row["agree"]

            # I added
            if agent_choice == category:
                correctness = "the interviewee's Answer is CORRECT."
            else:
                correctness = "the interviewee's Answer is WRONG."

            memory_content = (
                f"Question: {question}\n"
                f"interviewee answer: {agent_choice}\n"
                f"Interviewer reply: {interviewer_text}\n"
                f"{correctness}"
            )
            
            # I added a line to include question + agent answer in memory
            agent.remember(memory_content, 
                           time_step=idx)  

            education_results.append(
                {
                    "agent_pid": agent_pid,
                    "question": question,
                    "response": agent_choice,
                    "category": category,
                }
            )

        agent.save(population)
        return education_results

    def educate_agents(
        self,
        young_education_csv,
        old_education_csv,
        age_field="Age",
        age_threshold=40,
    ):
        """
        Run age-based education for all agents before the survey. 
        Created by Claude.
        No longer in use as of 16 Jul 2026
        """
        young_rows = self._load_education_csv(young_education_csv)
        old_rows = self._load_education_csv(old_education_csv)
        education_outputs = []

        for agent_pid, agent_meta in self.agent_registry.items():
            population = agent_meta["population"]
            agent_id = agent_meta["agent_id"]
            agent = GenerativeAgent(population, agent_id)

            raw_age = agent.scratch.get(age_field, None)
            try:
                age_value = int(raw_age)
            except (TypeError, ValueError):
                age_value = None

            if age_value is None:
                age_category = "unknown"
                education_rows = old_rows
            elif age_value < age_threshold:
                age_category = f"under {age_threshold}"
                education_rows = young_rows
            else:
                age_category = f"{age_threshold} and above"
                education_rows = old_rows

            print(
                f"Educating agent {agent_pid} with age {raw_age} -> {age_category}."
            )
            education_outputs.extend(
                self._educate_agent(agent_pid, education_rows, age_category)
            )

        return education_outputs
    
    def _intervention(self, agent_pid, bc_risk_df, age_field="Age", visual=False):
        """
        Performs a risk report intervention on a single agent based on their age
        """
        population = self.agent_registry[agent_pid]["population"]
        agent_id = self.agent_registry[agent_pid]["agent_id"]
        agent = GenerativeAgent(population, agent_id)

        # get Age
        raw_age = agent.scratch.get(age_field, None)
        try:
            age_value = int(raw_age)
        except (TypeError, ValueError):
            age_value = None

        # filter data frame and sample risk row
        if age_value is not None and age_value in bc_risk_df["AGE"].values:
            age_specific_df = bc_risk_df[bc_risk_df["AGE"] == age_value]
            sampled_row = age_specific_df.sample(n=1)
        else:
            print(f"Warning: Exact age '{raw_age}' for agent {agent_pid} ({agent_id}) not found in risk data. Sampling random row.")
            sampled_row = bc_risk_df.sample(n=1)

        risk_level = sampled_row["RISK"].to_string(index=False)

        if not visual:
            cancer_risk_report = (
                f"Thank you for taking part in BREATHE (Breast Screening Tailored for Her), a study designed to help women understand their personal risk of developing breast cancer. On average 1 in 13 women develops breast cancer in their lifetime (Singapore Cancer Registry, 1968−2017)\n"
                f"Patient Age: {age_value if age_value else 'Not Provided'}\n"
                f"Your predicted Breast Cancer Risk is: {risk_level}\n"
                f"On average 1 in 13 women develops breast cancer in their lifetime."
            )
            print(cancer_risk_report)

            if risk_level == "High":
                additional_recom = '''
                    These are BREATHE's additional recommendations based on your personalised risk classification:
                    − Get a one−stop breast care service at Ng Teng Fong General Hospital (NTFGH) or National University Hospital
                    (NUH). This includes a consultation with a specialist to discuss how to manage your breast health. Based on the
                    breast specialist's recommendation, additional diagnostic screening may be scheduled. This diagnostic screening
                    is not part of this research study. Visit any National University Polyclinic to get a referral letter for subsidized rates
                    at NTFGH or NUH.
                '''
            else:
                additional_recom = '''
                These are BREATHE's additional recommendations based on your personalised risk classification:
                − Perform routine breast self−examination once every month (see next page for steps).            
                '''

            screening_guidelines = ''
            if 40 <= age_value <= 49:
                screening_guidelines = '''
                \n The national breast cancer screening guideline for your age group (40 to 49 years) is to attend yearly
                mammography screening'''
            elif 35 <= age_value <= 39:
                screening_guidelines = '''
                Start mammography screening when you turn 40.
                \nThere are currently no recommendations based on national breast cancer screening guidelines for your age group
    (35 to 39 years).
                '''
            elif age_value >= 50:
                screening_guidelines = '''
                \n The national breast cancer screening guidelines for your age group (50 years and above) is to attend
    mammography screening once every two years.
                '''

            extra = '''
            Although your breast cancer risk may be estimated, this prediction does not mean that you will develop breast
            cancer. Some women with high estimated risk may never develop breast cancer; conversely, some women with
            low estimated risk may still develop breast cancer. Your risk of developing breast cancer may change over time. To manage your risk,
            Perform your monthly breast self-examination, Limit or stop your alcohol intake, Limit or stop smoking,
            Have a balanced diet which includes whole grains, fruit, vegetables and calcium-rich food, 
            select healthier choices that are lower in salt sugar and fat, and aim to exercise at least 150 minutes each week.

            If you have any questions:
            Speak to our BREATHE study coordinators at +65 6716 6341 or send an email to JHCampus_breathe@nuhs.edu.sg.
            Thank you for joining BREATHE.
            '''
            
            cancer_risk_report += additional_recom + screening_guidelines + extra
            agent.remember(cancer_risk_report, time_step=50)
            agent.save(population)

            print(f"Intervention report added to Agent {agent_pid} ({agent_id})'s memory.")
            agent.reflect(
                anchor=f"""
            Interpret how I feel and what I understand after receiving this breast cancer risk report:

            REPORT:
            {cancer_risk_report}
            """,
                reflection_count=3,
                time_step=20
            )
            agent.save(population)

        else:
            if 40 <= age_value <= 49:
                bc_pdffile = f"01_MODEL_INPUTS/Sample risk reports/BREATHE_{risk_level}_40 to 49_sample"
            elif 35 <= age_value <= 39:
                bc_pdffile = f"01_MODEL_INPUTS/Sample risk reports/BREATHE_{risk_level}_35 to 39_sample"
            elif age_value >= 50:
                bc_pdffile = f"01_MODEL_INPUTS/Sample risk reports/BREATHE_{risk_level}_50 to 59_sample"

            image_paths = [f"{bc_pdffile}-1.png", f"{bc_pdffile}-2.png"]
            print(f"Agent {agent_pid} ({agent_id}): Age_value: {age_value}, Risk Level: {risk_level}")
            # agent.remember(content="Interpret how I feel and what I understand after receiving this breast cancer risk report, Be as detailed as you can.", 
            #                time_step=50, 
            #                file_attachment=image_paths, 
            #                file_type="image")
            agent.remember(content="Thank you for taking part in BREATHE (Breast Screening Tailored for Her), a study designed to help women understand their personal risk of developing breast cancer. Breast Cancer Risk Report is attached.", 
                           time_step=50, 
                           file_attachment=image_paths, 
                           file_type="image")
            agent.save(population)

            print(f"Intervention report added to Agent {agent_pid} ({agent_id})'s memory.")
            # agent.reflect(
            #     anchor=f"""
            # What do I understand after reading the report?
            # Be specific and cite quotes or images that stand out from the report.
            # """,
            #     reflection_count=3,
            #     time_step=20,
            #     file_attachment=image_paths,
            #     file_type="image"
            # )
            # agent.save(population)

        # print(f"Reflection report added to Agent {agent_pid} ({agent_id})'s")

        # agent.infer_latent_state(
        #     time_step=20
        # )
        # agent.save(population)
        # print(f"Latent State added to Agent {agent_pid} ({agent_id})'s")

        
        return {
            "agent_pid": agent_pid,
            "age": age_value,
            "sampled_risk_data": sampled_row.to_dict()
        }

    def intervene_agents(self, bc_risk_csv, age_field="Age", visual=False, num_threads=4):
        """
        Objective: Uses aggregated BC Risk Report data to intervene with Agents
        """
        if not os.path.exists(bc_risk_csv):
            raise FileNotFoundError(f"Risk CSV not found at {bc_risk_csv}")
        
        bc_risk_df = pd.read_csv(bc_risk_csv)
        
        # Ensure 'AGE' column is present and formatted consistently
        if "AGE" not in bc_risk_df.columns:
            raise ValueError("The risk CSV must contain an 'AGE' column.")
        
        try:
            bc_risk_df["AGE"] = bc_risk_df["AGE"].astype(int)
        except Exception:
            pass
        
        # added multi threading
        manager = enlighten.get_manager()
        bar = manager.counter(total=len(self.agent_registry.keys()), desc="Intervention Progress", unit="agent")
        bar.refresh()
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(self._intervention, agent_pid, bc_risk_df, age_field=age_field, visual=visual)
                for agent_pid in self.agent_registry.keys()
            ]
            intervention_outputs = []
            for future in as_completed(futures):
                intervention_outputs.append(future.result())
                bar.update()

        return intervention_outputs
    
    
    def intervene_agents_indiv(self, bc_risk_csv, agent_registry, study_id_column="study_id", age_field="Age", risk_field="RISK.OUTPUT", visual=False, num_threads=4):
        """
        Objective: Uses actual Individual Ground truth data to intervene with BC Risk Report

        modification of previous function
        study_id_column: the column name storing study id in the bc_risk_csv
        """
        if not os.path.exists(bc_risk_csv):
            raise FileNotFoundError(f"Risk CSV not found at {bc_risk_csv}")
            
        bc_risk_df = pd.read_csv(bc_risk_csv)
        intervention_outputs = []

        def extract_agent_data(agent_pid, age_field, visual):
            """
            created helper function so it can be called by multithreader
            """
            agent_id = self.agent_registry[agent_pid]["agent_id"]
            agent_study_id = self.agent_registry[agent_pid]["study_id"]
            agent_data = bc_risk_df[bc_risk_df[study_id_column] == agent_study_id]
            
            # Sample 1 value from the RISK.OUTPUT column for this participant
            true_risk = agent_data[risk_field].values[0]
            if not true_risk:
                print(f"True risk not available. {true_risk}")
                true_risk = "Normal"
            # 3. Create a custom "mock" DataFrame just for this agent.
            mock_ages = list(range(1, 101))
            mock_df = pd.DataFrame({
                "AGE": mock_ages,
                "RISK": [true_risk] * len(mock_ages)
            })
            # Pass the mock dataframe into the original unmodified function.
            # No matter what age _intervention checks or samples, it will always get true_risk!
            result = self._intervention(agent_pid, mock_df, age_field=age_field, visual=visual)  
            return result
        
        # added multi threading 
        manager = enlighten.get_manager()
        bar = manager.counter(total=len(self.agent_registry.keys()), desc="Intervention Progress", unit="agent")
        bar.refresh()
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(extract_agent_data, agent_pid, age_field=age_field, visual=visual)
                for agent_pid in self.agent_registry.keys()
            ]
            intervention_outputs = []
            for future in as_completed(futures):
                intervention_outputs.append(future.result())
                bar.update()
            
               



        return intervention_outputs

    def _administer_to_agent(self, agent_pid, questions):
        population = self.agent_registry[agent_pid]["population"]
        agent_id = self.agent_registry[agent_pid]["agent_id"]
 
        agent = GenerativeAgent(population, agent_id)
        print(f"Generating {agent_pid} ({agent_id})'s response")
 
        order = []
        numerical_qs = {}   
        categorical_qs = {} 
 
        for key, meta in questions.items():
            q_type = meta.get("type", "numerical")
            opts = meta.get("options", [])
            order.append((q_type, key))
            if q_type == "numerical":
                numerical_qs[key] = opts
            else:
                categorical_qs[key] = opts
 
        numerical_responses = {}
        categorical_reasonings = {}
        numerical_reasonings = {}
        categorical_responses = {}
        numerical_response_dist = {}
        categorical_response_dist = {}
 
        if numerical_qs:
            num_out = agent.numerical_resp_sequential(numerical_qs)
            if num_out and "responses" in num_out:
                # Extract the flat list from the dictionary safely
                numerical_responses = dict(zip(numerical_qs.keys(), num_out["responses"]))
                numerical_reasonings = dict(zip(numerical_qs.keys(), num_out.get("reasonings", [])))
                numerical_response_dist = dict(zip(numerical_qs.keys(), num_out.get("response_distributions", [])))

 
        if categorical_qs:
            # Note: Changed to sequential to match how you process numerical
            cat_out = agent.categorical_resp_sequential(categorical_qs) 
            if cat_out and "responses" in cat_out:
                # Extract the flat list from the dictionary safely
                categorical_responses = dict(zip(categorical_qs.keys(), cat_out["responses"]))
                categorical_reasonings = dict(zip(categorical_qs.keys(), cat_out.get("reasonings", [])))
                categorical_response_dist = dict(zip(categorical_qs.keys(), cat_out.get("response_distributions", [])))

 
        # Reassemble both responses AND reasonings in the original order
        merged_responses = []
        merged_reasonings = []
        merged_response_dist = []
        for q_type, key in order:
            if q_type == "numerical":
                merged_responses.append(numerical_responses.get(key))
                merged_reasonings.append(numerical_reasonings.get(key, "N/A"))
                merged_response_dist.append(numerical_response_dist.get(key, "N/A"))

            else:
                merged_responses.append(categorical_responses.get(key))
                merged_reasonings.append(categorical_reasonings.get(key, "N/A"))
                merged_response_dist.append(categorical_response_dist.get(key, "N/A"))

 
        # Structure matches the original output dictionary exactly now
        output = {
            "responses": merged_responses,
            "reasonings": merged_reasonings,
            "response_distributions": merged_response_dist
        }
        
        output["agent_pid"] = agent_pid
        output["agent_id"] = agent_id
        output["temperature"] = agent.temperature
        output["model_used"] = agent.model_used
        output["characteristics"] = agent.scratch
        return output

    def _filter_agents(self, inclusion_criteria):
        if inclusion_criteria:
            # Apply inclusion criteria as filters on the DataFrame
            criteria = [
                (self.responses[question].isin(allowed_responses))
                for question, allowed_responses in inclusion_criteria.items()
            ]
            mask = pd.concat(criteria, axis=1).all(axis=1)
            filtered_agents = self.responses[mask]["agent_pid"].unique()
            return list(filtered_agents)
        return list(self.agent_registry)

    def survey(self, questions, inclusion_criteria={}, num_threads=4):
        filtered_agents = self._filter_agents(inclusion_criteria)

        if not filtered_agents:
            print("No agents meet the inclusion criteria.")
            return []
        
        manager = enlighten.get_manager()
        bar = manager.counter(total=len(filtered_agents), desc="Survey Progress", unit="agent")
        bar.refresh()
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(self._administer_to_agent, agent_pid, questions)
                for agent_pid in filtered_agents
            ]
            outputs = []
            for future in as_completed(futures):
                outputs.append(future.result())
                bar.update()
        
        bar.close()
        manager.stop()

        for output in outputs:
            # print("Raw outputs", output)
            if (
                not output
                or "responses" not in output
                or len(output["responses"]) != len(questions)
            ):
                print(
                    f"Skipping invalid output for agent {output.get('agent_pid', 'unknown') if output else 'unknown'} with {output}"
                )
                continue
            response_data = {
                question: output["responses"][i]
                for i, question in enumerate(questions.keys())
            }
            response_data["agent_pid"] = output["agent_pid"]

            if (self.responses["agent_pid"] == output["agent_pid"]).any():
                idx = self.responses[
                    self.responses["agent_pid"] == output["agent_pid"]
                ].index
                for key, value in response_data.items():
                    self.responses.loc[idx, key] = value
            else:
                self.responses = pd.concat(
                    [self.responses, pd.DataFrame([response_data])], ignore_index=True
                )

        return outputs
