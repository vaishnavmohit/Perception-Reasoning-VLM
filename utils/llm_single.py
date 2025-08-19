import os
from typing import Any, List, Optional

from utils.common import encode_image_to_base64, encode_image_to_base64_shrink
from utils.ollama_schema import ImageDescription, WinogroundDescription
from utils.llm_client import LLMClient

# Single LLM client instance
llm_client = LLMClient()


def llm_inference_multimodal(model_name: str, prompt: str, image_path: Optional[str] = None, temp: float = 0.0, max_tokens: int = 3000) -> Any:
    """Wrapper for sending a single-image multimodal request via the LLMClient.

    This mirrors the previous `llm_inference_multimodal` but delegates to the
    centralized client to keep provider logic in one place.
    """
    if image_path is None:
        raise ValueError("image_path must be provided for multimodal inference")

    image_b64 = encode_image_to_base64(image_path)
    return llm_client.chat_with_images(model_name=model_name, prompt=prompt, images=[image_b64], temp=temp, max_tokens=max_tokens)


def llm_inference_text(model_name: str, system_prompt: Optional[str] = None, user_prompt: Optional[str] = None, messages: Optional[list] = None, temp: float = 0.0, max_tokens: int = 3000, num_ctx: Optional[int] = None, **kwargs) -> Any:
    """Text-only chat wrapper that delegates to the LLMClient.

    Backwards-compatible: accepts `num_ctx` and arbitrary kwargs so callers using
    older helper signatures don't break.
    """
    return llm_client.text_chat(model_name=model_name, messages=messages, system_prompt=system_prompt, user_prompt=user_prompt, temp=temp, max_tokens=max_tokens)


# Backwards compatibility alias used by older modules
llm_inference = llm_inference_text

