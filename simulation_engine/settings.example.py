from pathlib import Path


# ================= LM STUDIO Specific Config ===================
OPENAI_API_KEY = "lm-studio"
OPENAI_API_BASE_URL = "http://127.0.0.1:1234/v1"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
# LLM_MODELS = "google/gemma-4-e4b"
LLM_MODELS = [
    # "qwen3.5-9b-mlx",
    "google/gemma-4-e4b"
]
VISION_LLM_MODEL = "google/gemma-4-e4b"

# ================== OLLAMA SPECIFIC CONFIGS ====================

# OPENAI_API_KEY = "ollama"
# OPENAI_API_BASE_URL = "http://localhost:11434/v1"
# EMBEDDING_MODEL = "nomic-embed-text:v1.5"
# LLM_MODELS = "qwen3:4b-instruct"

# EMBEDDING_MODEL = "snowflake-arctic-embed:335m"
# EMBEDDING_MODEL = "rjmalagon/gte-qwen2-1.5b-instruct-embed-f16"
# LLM_MODELS = "qwen3:latest"
# LLM_MODELS = "qwen3:4b"

KEY_OWNER = LLM_MODELS # not important; it is just a necessary placeholder for API calls, any field accepted

DEBUG = False

MAX_CHUNK_SIZE = 4

BASE_DIR = f"{Path(__file__).resolve().parent.parent}"
POPULATIONS_DIR = f"{BASE_DIR}/agent_bank/populations"
LLM_PROMPT_DIR = f"{BASE_DIR}/simulation_engine/prompt_template"
LIKERTQN_SINGULAR_PROMPT_TEMPLATE = f"{BASE_DIR}/simulation_engine/prompt_template/generative_agent/interaction/numerical_resp/singular_v3.txt"
NOMINALQN_SINGULAR_PROMPT_TEMPLATE = f"{BASE_DIR}/simulation_engine/prompt_template/generative_agent/interaction/categorical_resp/singular_v3.txt"


LLM_TEMPERATURE = 0.6
LLM_MAX_TEMPERATURE = 0.6
LLM_MIN_TEMPERATURE = 0.6
