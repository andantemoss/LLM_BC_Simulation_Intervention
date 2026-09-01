import math
import sys
import datetime
import random
import string
import re

from numpy import dot
from numpy.linalg import norm

from simulation_engine.settings import *
from simulation_engine.global_methods import *
from simulation_engine.gpt_structure import *
from simulation_engine.llm_json_parser import *

from tqdm.auto import tqdm


def _main_agent_desc(agent, anchor):
    agent_desc = ""
    agent_desc += f"Self description: {agent.get_self_description()}\n==\n"
    agent_desc += f"Other information the person knows:\n\n"

    retrieved = agent.memory_stream.retrieve([anchor], 0, n_count=120)
    if len(retrieved) == 0:
        return agent_desc
    nodes = list(retrieved.values())[0]
    for node in nodes:
        agent_desc += f"{node.content}\n"
    return agent_desc


def _utterance_agent_desc(agent, anchor):
    agent_desc = ""
    agent_desc += f"Self description: {agent.get_self_description()}\n==\n"
    agent_desc += f"Other observations the person knows:\n\n"

    retrieved = agent.memory_stream.retrieve([anchor], 0, n_count=120)
    if len(retrieved) == 0:
        return agent_desc

    nodes = list(retrieved.values())[0]
    for node in nodes:
        agent_desc += f"{node.content}\n"
    return agent_desc


def run_gpt_generate_categorical_resp(
    agent_desc,
    questions,
    prompt_version="1",
    gpt_version="GPT4o",
    verbose=False,
    temperature: float = None
):

    def create_prompt_input(agent_desc, questions):
        str_questions = ""
        for key, val in questions.items():
            str_questions += f"Q: {key}\n"
            str_questions += f"Option: {val}\n\n"
        str_questions = str_questions.strip()
        return [agent_desc, str_questions]

    def _func_clean_up(gpt_response, prompt=""):
        # print("For debugging", Fore.LIGHTGREEN_EX+gpt_response+Fore.RESET+"\n")
        json_dict = extract_first_json_dict(gpt_response)
        if json_dict is None:
            responses, reasonings = extract_first_json_dict_categorical(gpt_response)
            return {
                "responses": responses,
                "reasonings": reasonings,
                "response_distributions": [],
            }

        def _normalize_key(k):
            try:
                return int(k)
            except Exception:
                return str(k)

        responses = []
        reasonings = []
        response_distributions = []

        items = []  

        # based on whether the LLM returns a list inside a dictionary or dictionary inside a dictionary
        if isinstance(json_dict, list):  
            items = json_dict  
        elif isinstance(json_dict, dict):  
            if all(isinstance(v, dict) for v in json_dict.values()) and any(
                isinstance(k, str) and k.isdigit() for k in json_dict.keys()
            ):
                items = [json_dict[k] for k in sorted(json_dict.keys(), key=_normalize_key)]  
            elif {"Q", "Response"}.issubset(json_dict.keys()):
                items = [json_dict]  
            elif all(isinstance(v, dict) for v in json_dict.values()):
                items = list(json_dict.values())  

        # try different spelling to extract the response Distribution
        for item in items:  
            if not isinstance(item, dict):
                continue
            responses.append(item.get("Response"))
            reasonings.append(item.get("Reasoning"))
            dist = next((item.get(k) for k in ("ResponseDistribution", "response_distribution", "response_distributions") if item.get(k) is not None), None)
            response_distributions.append(dist)


        return {
            "responses": responses,
            "reasonings": reasonings,
            "response_distributions": response_distributions,
        }

    def _get_fail_safe():
        return None

    if len(questions) > 1:
        prompt_lib_file = f"{LLM_PROMPT_DIR}/generative_agent/interaction/categorical_resp/batch_v1.txt"

    else:
        prompt_lib_file = NOMINALQN_SINGULAR_PROMPT_TEMPLATE

    prompt_input = create_prompt_input(agent_desc, questions)
    fail_safe = _get_fail_safe()

    output, prompt, prompt_input, fail_safe = chat_safe_generate(
        prompt_input,
        prompt_lib_file,
        gpt_version,
        1,
        fail_safe,
        _func_clean_up,
        verbose,
        temperature=temperature,
    )

    return output, [output, prompt, prompt_input, fail_safe]


def categorical_resp(agent, questions):
    anchor = " ".join(list(questions.keys()))
    agent_desc = _main_agent_desc(agent, anchor)
    return run_gpt_generate_categorical_resp(
        agent_desc,
        questions,
        "1",
        # LLM_MODELS,
        gpt_version=agent.model_used,
        verbose=False,
        temperature=agent.temperature,
    )[0]


def categorical_resp_sequential(agent, questions):
    """
    I added  this function to split one long question into multiple questions
    """
    responses = []
    reasonings = []
    response_distributions = []

    for question, options in questions.items():
        single_question = {question: options}
        anchor = question
        agent_desc = _main_agent_desc(agent, anchor)
        result = run_gpt_generate_categorical_resp(
            agent_desc,
            single_question,
            "1",
            # LLM_MODELS,
            gpt_version=agent.model_used,
            verbose=False,
            temperature=agent.temperature
        )[0]

        if result is None:
            responses.append(None)
            reasonings.append(None)
            response_distributions.append(None)
            continue

        answer_list = result.get("responses", [])
        responses.append(answer_list[0] if answer_list else None)

        reasoning_list = result.get("reasonings", [])
        reasonings.append(reasoning_list[0] if reasoning_list else None)

        dist_list = result.get("response_distributions", [])
        response_distributions.append(dist_list[0] if dist_list else None)

    return {
        "responses": responses,
        "reasonings": reasonings,
        "response_distributions": response_distributions,
    }


def run_gpt_generate_numerical_resp(
    agent_desc,
    questions,
    float_resp,
    prompt_version="1",
    gpt_version="GPT4o",
    verbose=False,
    temperature: float = None,
):

    def create_prompt_input(agent_desc, questions, float_resp):
        str_questions = ""
        for key, val in questions.items():
            str_questions += f"Q: {key}\n"
            str_questions += f"Range: {str(val)}\n\n"
        str_questions = str_questions.strip()

        if float_resp:
            resp_type = "float"
        else:
            resp_type = "integer"
        return [agent_desc, str_questions, resp_type]

    def _func_clean_up(gpt_response, prompt=""):
        json_dict = extract_first_json_dict(gpt_response)
        if json_dict is not None:
            def _normalize_key(k):
                try:
                    return int(k)
                except Exception:
                    return str(k)

            responses = []
            reasonings = []
            response_distributions = []

            items = []  
            if isinstance(json_dict, list):  
                items = json_dict  
            elif isinstance(json_dict, dict):  
                if all(isinstance(v, dict) for v in json_dict.values()) and any(
                    isinstance(k, str) and k.isdigit() for k in json_dict.keys()
                ):
                    items = [json_dict[k] for k in sorted(json_dict.keys(), key=_normalize_key)]  
                elif {"Q", "Response"}.issubset(json_dict.keys()):
                    items = [json_dict]  
                elif all(isinstance(v, dict) for v in json_dict.values()):
                    items = list(json_dict.values())  

            for item in items:  
                if not isinstance(item, dict):
                    continue
                responses.append(item.get("Response"))
                reasonings.append(item.get("Reasoning"))
                response_distributions.append(
                    item.get("ResponseDistribution")
                    or item.get("response_distribution")
                )
            return {
                "responses": responses,
                "reasonings": reasonings,
                "response_distributions": response_distributions,
            }

        responses, reasonings = extract_first_json_dict_numerical(gpt_response)
        ret = {
            "responses": responses,
            "reasonings": reasonings,
            "response_distributions": [],
        }
        return ret

    def _get_fail_safe():
        return None

    if len(questions) > 1:
        prompt_lib_file = f"{LLM_PROMPT_DIR}/generative_agent/interaction/numerical_resp/batch_v1.txt"

    else:
        prompt_lib_file = LIKERTQN_SINGULAR_PROMPT_TEMPLATE

    prompt_input = create_prompt_input(agent_desc, questions, float_resp)

    fail_safe = _get_fail_safe()

    output, prompt, prompt_input, fail_safe = chat_safe_generate(
        prompt_input,
        prompt_lib_file,
        gpt_version,
        1,
        fail_safe,
        _func_clean_up,
        verbose,
        temperature=temperature,
    )

    if float_resp:
        output["responses"] = [float(i) if i is not None else None for i in output["responses"]]
    else:
        output["responses"] = [int(i) if i is not None else None for i in output["responses"]]

    return output, [output, prompt, prompt_input, fail_safe]


def numerical_resp(agent, questions, float_resp):
    anchor = " ".join(list(questions.keys()))
    agent_desc = _main_agent_desc(agent, anchor)
    
    return run_gpt_generate_numerical_resp(
        agent_desc,
        questions,
        float_resp,
        "1",
        # LLM_MODELS,
        agent.model_used,
        False,
        temperature=agent.temperature,
    )[0]


def numerical_resp_sequential(agent, questions, float_resp=False):
    """
    Similar to `categorical_resp_sequential` but for numerical responses.
    Splits multi-question numerical prompts into single-question calls to
    `run_gpt_generate_numerical_resp` and returns aggregated responses.
    """
    responses = []
    reasonings = []
    response_distributions = []

    for question, scale in questions.items():
        single_question = {question: scale}
        anchor = question
        agent_desc = _main_agent_desc(agent, anchor)
        result = run_gpt_generate_numerical_resp(
            agent_desc,
            single_question,
            float_resp,
            "1",
            # LLM_MODELS,
            agent.model_used,
            False,
            temperature=agent.temperature,
        )[0]

        if result is None:
            responses.append(None)
            reasonings.append(None)
            response_distributions.append(None)
            continue

        answer_list = result.get("responses", [])
        responses.append(answer_list[0] if answer_list else None)

        reasoning_list = result.get("reasonings", [])
        reasonings.append(reasoning_list[0] if reasoning_list else None)

        dist_list = result.get("response_distributions", [])
        response_distributions.append(dist_list[0] if dist_list else None)

    return {
        "responses": responses,
        "reasonings": reasonings,
        "response_distributions": response_distributions,
    }


def run_gpt_generate_utterance(
    agent_desc,
    str_dialogue,
    context,
    prompt_version="1",
    gpt_version="GPT4o",
    verbose=False,
    temperature: float = None,
):

    def create_prompt_input(agent_desc, str_dialogue, context):
        return [agent_desc, context, str_dialogue]

    def _func_clean_up(gpt_response, prompt=""):
        utterance = extract_first_json_dict(gpt_response)["utterance"]
        return utterance

    def _get_fail_safe():
        return None

    prompt_lib_file = f"{LLM_PROMPT_DIR}/generative_agent/interaction/utternace/utterance_v1.txt"

    prompt_input = create_prompt_input(agent_desc, str_dialogue, context)
    fail_safe = _get_fail_safe()

    output, prompt, prompt_input, fail_safe = chat_safe_generate(
        prompt_input,
        prompt_lib_file,
        gpt_version,
        1,
        fail_safe,
        _func_clean_up,
        verbose,
        temperature=temperature,
    )

    return output, [output, prompt, prompt_input, fail_safe]


def utterance(agent, curr_dialogue, context):
    str_dialogue = ""
    for row in curr_dialogue:
        str_dialogue += f"[{row[0]}]: {row[1]}\n"
    str_dialogue += f"[{agent.get_fullname()}]: [Fill in]\n"

    anchor = str_dialogue
    agent_desc = _utterance_agent_desc(agent, anchor)

    return run_gpt_generate_utterance(
        agent_desc,
        str_dialogue,
        context,
        "1",
        # LLM_MODELS,
        agent.model_used,
        False,
        temperature=agent.temperature,
    )[0]


##  Ask function.
def run_gpt_generate_ask(
    agent_desc,
    questions,
    prompt_version="1",
    gpt_version="GPT4o",
    verbose=False,
    temperature: float = None,
):

    def create_prompt_input(agent_desc, questions):
        str_questions = ""
        i = 1
        for q in questions:
            str_questions += f"Q{i}: {q['question']}\n"
            str_questions += f"Type: {q['response-type']}\n"
            if q["response-type"] == "categorical":
                str_questions += f"Options: {', '.join(q['response-options'])}\n"
            elif q["response-type"] in ["int", "float"]:
                str_questions += f"Range: {q['response-scale']}\n"
            elif q["response-type"] == "open":
                char_limit = q.get("response-char-limit", 200)
                str_questions += f"Character Limit: {char_limit}\n"
            str_questions += "\n"
            i += 1
        return [agent_desc, str_questions.strip()]

    def _func_clean_up(gpt_response, prompt=""):
        responses = extract_first_json_dict(gpt_response)
        return responses

    def _get_fail_safe():
        return None

    prompt_lib_file = f"{LLM_PROMPT_DIR}/generative_agent/interaction/ask/batch_v1.txt"

    prompt_input = create_prompt_input(agent_desc, questions)
    fail_safe = _get_fail_safe()

    output, prompt, prompt_input, fail_safe = chat_safe_generate(
        prompt_input,
        prompt_lib_file,
        gpt_version,
        1,
        fail_safe,
        _func_clean_up,
        verbose,
        temperature=temperature,
    )

    return output, [output, prompt, prompt_input, fail_safe]
