"""
Module: llm_sentiment
Description: Performs sentiment analysis on individual news articles using 
             a local LLaMA model. Includes robust JSON parsing and error recovery.
"""

import json
import re
import logging
import sys
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

class LLMSentimentAnalyzer:
    """
    Wrapper for LLaMA model to analyze financial news sentiment.
    """
    
    def __init__(self, llm_instance: Any):
        self.llm = llm_instance
        self.max_input_tokens = 2048
        self.max_output_tokens = 150

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 characters)."""
        return len(text) // 4

    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """Safely truncate text to fit context window."""
        estimated = self._estimate_tokens(text)
        if estimated > max_tokens:
            char_limit = max_tokens * 4
            logger.debug(f"Truncating input from {len(text)} to {char_limit} chars.")
            return text[:char_limit] + "..."
        return text

    def analyze_single_article(self, article: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyzes a single article. Returns a dictionary with sentiment metrics.
        
        Returns:
            Dict containing:
            - sentiment_score (float): -1.0 to 1.0
            - confidence (float): 0.0 to 1.0
            - reasoning (str): Explanation
        """
        default_response = {
            "sentiment_score": 0.0, 
            "confidence": 0.0, 
            "reasoning": "Analysis failed or model not loaded."
        }

        if not self.llm:
            logger.error("LLM instance is None. Cannot analyze article.")
            return default_response

        try:
            title = article.get('title', '')
            description = article.get('description', '')
            full_text = f"{title}. {description}"
            safe_text_tokens = self.max_input_tokens - 250
            clean_text = self._truncate_text(full_text, safe_text_tokens)

            prompt = f"""### Instruction:
Analyze the financial sentiment of this headline. Return JSON.

### Input:
{clean_text}

### Response:
"""

            self.llm.reset()
            output = self.llm(
                prompt,
                max_tokens=self.max_output_tokens,
                stop=["}"], 
                echo=False,
                temperature=0.6, 
                top_p=0.9
            )

            response_text = output['choices'][0]['text'].strip()
            if not response_text.endswith("}"):
                response_text += "}"
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response_text
            data = json.loads(json_str)
            reasoning = data.get("rationale") or data.get("reasoning") or "No reasoning provided."
            
            sentiment = float(data.get("sentiment_score", 0.0))
            sentiment = max(-1.0, min(1.0, sentiment))
            confidence = float(data.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))

            return {
                "sentiment_score": sentiment,
                "confidence": confidence,
                "reasoning": reasoning
            }

        except json.JSONDecodeError:
            logger.warning(f"JSON Parse Error. Raw LLM output: {response_text[:100]}...")
            return default_response
            
        except Exception as e:
            logger.error(f"Inference Exception: {str(e)}")
            return default_response