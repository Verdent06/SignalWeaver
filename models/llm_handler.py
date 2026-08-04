# models/llm_handler.py
import json
import os
import sys
import logging
import warnings
import ctypes
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)

try:
    from llama_cpp import Llama, llama_log_set
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    Llama = None  # type: ignore
    llama_log_set = None  # type: ignore
    LLAMA_CPP_AVAILABLE = False
    print(
        "WARNING: llama-cpp-python not installed; LLM features disabled.",
        file=sys.stderr,
    )

from utils.config_loader import CONFIG

# --- SILENCE C++ LOGS (The "Metal" Garbage) ---
# Define a C-compatible callback that does nothing
def silence_log_callback(level, text, user_data):
    pass

# Create the C function pointer
CMPFUNC = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
c_callback = CMPFUNC(silence_log_callback)

# Register the callback with llama.cpp to intercept all stderr output
try:
    if LLAMA_CPP_AVAILABLE and llama_log_set is not None:
        llama_log_set(c_callback, ctypes.c_void_p())
except Exception:
    pass  # If log suppression fails, we proceed anyway
# -----------------------------------------------

def load_llm() -> Optional[Llama]:
    """
    Load LLaMA model silently with Metal acceleration.
    Returns None if llama-cpp missing, path unset, or load fails.
    """
    if not LLAMA_CPP_AVAILABLE or Llama is None:
        return None

    try:
        model_path = CONFIG.get("llm", {}).get("model_path")
        
        if not model_path or not os.path.exists(model_path):
            return None

        # Production configuration
        # n_gpu_layers=-1 puts the whole GGUF on Metal. Fine alone; OOMs if MPNet
        # is also on MPS. Embeddings default to CPU — keep Metal for the LLM.
        # Override with LLAMA_N_GPU_LAYERS=0 to force CPU if Metal still OOMs.
        n_gpu_layers = int(os.getenv("LLAMA_N_GPU_LAYERS", "-1"))
        params = {
            "model_path": model_path,
            "n_ctx": 2048,
            "n_threads": 6,
            "n_batch": 128,
            "n_gpu_layers": n_gpu_layers,
            "verbose": False,       # Disable Python-level verbose
            "use_mmap": True,
            "use_mlock": False,
        }

        # Suppress warnings and stdout/stderr during loading
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Additional layer of silence for any C-level prints that slip through
            try:
                # Redirect stderr to devnull temporarily
                devnull = os.open(os.devnull, os.O_WRONLY)
                old_stderr = os.dup(2)
                sys.stderr.flush()
                os.dup2(devnull, 2)
                os.close(devnull)
                
                llm = Llama(**params)
                
            finally:
                # Restore stderr
                os.dup2(old_stderr, 2)
                os.close(old_stderr)

        return llm

    except Exception:
        return None

def get_llm_recommendation(
    llm: Llama, 
    ticker: str, 
    info: Dict[str, Any], 
    fundamentals: Dict[str, float], 
    final_score: float, 
    news_sentiment: float, 
    macro_score: float, 
    company_name: str
) -> Tuple[float, str]:
    """
    Generates recommendation silently.
    """
    if not llm:
        return 0.0, "LLM unavailable."

    prompt = f"""### Instruction:
You are a financial analyst. Analyze {company_name} ({ticker}) based on the data below.
- Fundamentals (0-1): Growth={fundamentals.get('E', 0):.2f}, Value={fundamentals.get('V', 0):.2f}
- Macro Score (0-1): {macro_score:.2f}
- News Sentiment (-1 to 1): {news_sentiment:.2f}
- Quantitative Score: {final_score:.2f}
- Price: ${info.get('currentPrice', 'N/A')}, PE: {info.get('trailingPE', 'N/A')}

Return a JSON object with:
1. "score": A float between -1.0 (Strong Sell) and 1.0 (Strong Buy).
2. "recommendation": "Buy", "Hold", or "Sell".
3. "reasoning": A brief, professional justification (max 50 words).

### Response:
{{
"score":"""

    try:
        output = llm(
            prompt, 
            max_tokens=200,
            stop=["}", "```"], 
            echo=False,
            temperature=0.1,
            top_p=0.9
        )
        
        raw_text = output['choices'][0]['text'].strip()
        json_str = '{"score":' + raw_text
        if not json_str.endswith("}"):
            json_str += "}"
            
        result = json.loads(json_str)
        
        score = float(result.get("score", 0.0))
        score = max(-1.0, min(1.0, score))
        
        reasoning = result.get("reasoning", "No detailed reasoning provided.")
        
        return score, reasoning

    except Exception:
        return 0.0, "AI Analysis failed."