import base64
import random
from typing import List, Union

import openai
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from simulation_engine.settings import *

openai.api_key = OPENAI_API_KEY
openai.api_base = OPENAI_API_BASE_URL


def get_openai_client() -> openai.OpenAI:
    return openai.OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_API_BASE_URL)


# ============================================================================
# #######################[SECTION 1: HELPER FUNCTIONS] #######################
# ============================================================================


def print_run_prompts(
    prompt_input: Union[str, List[str]], prompt: str, output: str, temperature: float = None
) -> None:
    print(f"=== START =======================================================")
    print("~~~ prompt_input    ----------------------------------------------")
    print(prompt_input, "\n")
    print("~~~ prompt    ----------------------------------------------------")
    print(prompt, "\n")
    print("~~~ temperature -------------------------------------------------")
    print(f"{temperature if temperature is not None else 'N/A'}", "\n")
    print("~~~ output    ----------------------------------------------------")
    print(output, "\n")
    print("=== END ==========================================================")
    print("\n\n\n")


def generate_prompt(prompt_input: Union[str, List[str]], prompt_lib_file: str) -> str:
    """Generate a prompt by replacing placeholders in a template file with
    input."""
    if isinstance(prompt_input, str):
        prompt_input = [prompt_input]
    prompt_input = [str(i) for i in prompt_input]

    with open(prompt_lib_file, "r") as f:
        prompt = f.read()

    for count, input_text in enumerate(prompt_input):
        prompt = prompt.replace(f"!<INPUT {count}>!", input_text)

    if "<commentblockmarker>###</commentblockmarker>" in prompt:
        prompt = prompt.split("<commentblockmarker>###</commentblockmarker>")[1]

    return prompt.strip()


# ============================================================================
# ####################### [SECTION 2: SAFE GENERATE] #########################
# ============================================================================

# only retry for text inputs
# Added a retry feature if model fails to generate a response, which seems to happen quite often

def is_loading_error(exception: Exception) -> bool:
    # Helper to check if the error is specifically about the model not loading/unloaded
    err_msg = str(exception).lower()
    return "400" in err_msg and ("loading" in err_msg or "unloaded" in err_msg)

def log_retry(retry_state):
    attempt = retry_state.attempt_number
    max_attempts = 4
    sleep_time = retry_state.next_action.sleep
    print(f"⚠️ Model still loading. Retry {attempt}/{max_attempts} failed; retrying in {sleep_time:.1f}s...")
@retry(
    retry=retry_if_exception(is_loading_error),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=20),
    before_sleep=log_retry,
)
def _execute_gpt_request(client, model, prompt, max_tokens, temperature, extra_body):
    # function that calls API and throws exceptions if they occur
    response = client.chat.completions.create(
        model=model,
        messages=[
            # {"role": "system", "content": "You are a Singaporean woman. Match the ethnicity given. Speak in natural Singaporean English (Singlish). Do not use formal American or British English. Use short conversational sentences and occasional Singlish particles (lah, leh, lor, ah, mah). Sound like a real person answering a survey, not a chatbot or academic writer."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        extra_body=extra_body,
    )
    return response.choices[0].message.content


def gpt_request(
    prompt: str,
    model: str = "qwen3:latest",
    max_tokens: int = 1500,
    no_think: bool = False,
    temperature: float = None,
) -> str:
    
    # Make a request to local LLM model and retry if model still loading
    try:
        client = get_openai_client()

        extra_body = {
            "thinking_budget": 2048,
            "options": {
                "no_think": True, 
                "reasoning_effort": "None"
            }
        } if no_think else None
        
        if temperature is None: # set default temperature
            temperature = LLM_TEMPERATURE

        # Call the retrying function
        return _execute_gpt_request(
            client, model, prompt, max_tokens, temperature, extra_body
        )
        
    except Exception as e:
        # If all retries fail
        return f"GENERATION ERROR: {str(e)}"


def gpt_vision_request(messages: List[dict], model = "gemma-sea-lion-v4.5-e2b-it",
                    max_tokens: int = 1500, temperature: float = None) -> str:
    """
    Make a request to a Vision model.
    """
    try:
        client = get_openai_client()
        if temperature is None:
            temperature = LLM_TEMPERATURE
        response = client.chat.completions.create(
            model=VISION_LLM_MODEL,
            messages=messages, max_tokens=max_tokens, temperature=temperature
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"GENERATION ERROR: {str(e)}"


def chat_safe_generate(
    prompt_input: Union[str, List[str]],
    prompt_lib_file: str,
    gpt_version: str = "gpt-4o",
    repeat: int = 1,
    fail_safe: str = "error",
    func_clean_up: callable = None,
    verbose: bool = False,
    max_tokens: int = 1500,
    file_attachment: Union[str, List[str]] = None,
    file_type: str = None,
    no_think: bool = False,
    temperature: float = None,
) -> tuple:
    """Generate a response using GPT models with error handling & retries."""
    actual_temperature = temperature if temperature is not None else random.uniform(0.4, 0.9)

    if file_attachment and file_type:
        prompt = generate_prompt(prompt_input, prompt_lib_file)
        messages = [{"role": "user", "content": prompt}]
        

        if file_type.lower() == "image":
            if isinstance(file_attachment, str):
                file_attachment = [file_attachment]

            content = [
                {
                    "type": "text",
                    "text": prompt,
                }
            ]

            for image_path in file_attachment:
                with open(image_path, "rb") as image_file:
                    base64_image = base64.b64encode(image_file.read()).decode("utf-8")

                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        },
                    }
                )

            messages = [
                {
                    "role": "user",
                    "content": content,
                }
            ]
            for i in range(repeat):
                try:
                    response = gpt_vision_request(messages, model=gpt_version, max_tokens=max_tokens,temperature=actual_temperature)
                    if response != "GENERATION ERROR":
                        break

                except Exception:
                    response = "GENERATION ERROR"

            else:
                response = fail_safe

            # print(Fore.CYAN+f"Full response: \n{response}")



    else: # no file attachment
        prompt = generate_prompt(prompt_input, prompt_lib_file)
        # print(Fore.MAGENTA+"/"*120)
        # print(Fore.MAGENTA+f"Full prompt {prompt}")
        # print(Fore.MAGENTA+"/"*120)

        for i in range(repeat):
            response = gpt_request(
                prompt,
                model=gpt_version,
                max_tokens=max_tokens,
                no_think=no_think,
                temperature=actual_temperature,
            )
            if response != "GENERATION ERROR":
                break
        else:
            response = fail_safe
        
        # print(Fore.CYAN+f"Full response: \n{response}")

    if func_clean_up:
        response = func_clean_up(response, prompt=prompt)

    if verbose or DEBUG:
        print_run_prompts(prompt_input, prompt, response, temperature=actual_temperature)

    return response, prompt, prompt_input, fail_safe


# ============================================================================
# #################### [SECTION 3: OTHER API FUNCTIONS] ######################
# ============================================================================


def get_text_embedding(text: str, model: str = EMBEDDING_MODEL) -> List[float]:
    """Generate an embedding for the given text using OpenAI's API."""
    if not isinstance(text, str) or not text.strip():
        # raise ValueError("Input text must be a non-empty string.")
        print(text)
        print("Input text must be a non-empty string")
        text = "Placeholder"

    text = text.replace("\n", " ").strip()
    client = get_openai_client()
    response = client.embeddings.create(input=[text], model=model).data[0].embedding
    return response