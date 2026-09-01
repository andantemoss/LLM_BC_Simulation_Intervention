## Reproducibility and LM Studio Configuration

The experiments were conducted with **LM Studio** through its OpenAI-compatible API. We does not include LLM model weights. Instead, the model configuration and versions are provided here. For LM Studio, models can be either downloaded directly from hugging face and added to the `~/.lmstudio/models/` or downloaded directly from their in-built UI.

### LM Studio Setup

The simulations were run using:

| Setting | Configuration |
|---|---|
| LM Studio version | `0.4.21 (Build 2)` |
| MLX Runtime version | `v1.11.0` |
| API endpoint | `http://127.0.0.1:1234/v1` |
| Hardware | `Macbook Pro (16-inch, 2021 version, Apple M1 Max Chip, 64GB RAM)` |
| Backend* | `MLX` |
| Operating system | `MacOS Tahoe v26.5.2` |

\*GGUF backend can also be used, just that MLX is more ideal for Apple ARM hardware. If GGUF is used, one must look for corresponding GGUF model.

The local API endpoint can be changed in `simulation_engine/settings.py` to support other OpenAI-compatible runtimes such as Ollama or llama.cpp.

### Models Used

The models and specific model versions/checkpoints used to run the experiments are listed below. **Experiment 1** refers to the pre-intervention survey, and **Experiment 2** refers to the post-intervention survey.

The dates below indicate the model version used in the experiments, rather than the original model release date. 

| Model role | Model/version used | Version used on | Model repository | Usage |
|---|---|---|---|---|
| Vision/Text Generation Model | `Qwen3.5 9B MLX 4Bit` | 23 Mar 2026 | [LM Studio](https://lmstudio.ai/models/qwen/qwen3.5-9b)<br>[Hugging Face (specific commit)](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/commit/938d8919941c6e7efd3c7150eff7fe9d12afa631) | Experiment 1 & 2 |
| Vision/Text Generation Model | `Gemma 4 E4B-IT MLX 4Bit` | 10 Apr 2026 | [LM Studio](https://lmstudio.ai/models/google/gemma-4-e4b)<br>[Hugging Face](https://huggingface.co/mlx-community/gemma-4-e4b-it-4bit) | Experiment 1 & 2 |
| Embedding Model | `nomic-ai/nomic-embed-text-v1.5-GGUF` | Provided by LM Studio | [Hugging Face](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | Used to generate embeddings for memory storage. This model is not central to the experiments, since each agent uses only one memory corresponding to the breast cancer risk report. It was retained from the original/adapted codebase. |

For example, the model configuration in `simulation_engine/settings.py` when running the experiments using Gemma 4 E4B looks like:

```python
from pathlib import Path
# ================= LM STUDIO Specific Config ===================
OPENAI_API_KEY = "lm-studio"
OPENAI_API_BASE_URL = "http://127.0.0.1:1234/v1"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
LLM_MODELS = [
    "google/gemma-4-e4b"
]
VISION_LLM_MODEL = "google/gemma-4-e4b"
KEY_OWNER = LLM_MODELS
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
```

while when running on the Qwen3.5-9B model, it looks like:
```python
from pathlib import Path
# ================= LM STUDIO Specific Config ===================
OPENAI_API_KEY = "lm-studio"
OPENAI_API_BASE_URL = "http://127.0.0.1:1234/v1"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"
LLM_MODELS = [
    "qwen3.5-9b-mlx",
]
VISION_LLM_MODEL = "google/gemma-4-e4b"
KEY_OWNER = LLM_MODELS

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
```