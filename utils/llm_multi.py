import os
from typing import List, Any, Optional

from utils.common import encode_image_to_base64
from utils.llm_client import LLMClient

# Single, centralized LLM client for this process
llm_client = LLMClient()


def llm_inference_stage1(model_name: str, prompt: str, image_path: str, image_path_arr: List[str], temp: float = 0.0, max_tokens: int = 3000, include_test: bool = False, num_ctx: Optional[int] = None) -> Any:
    """Multimodal inference for multiple images.

    This delegates to the centralized `LLMClient` which handles provider
    selection and conversion.
    """
    if include_test:
        base64_images = [encode_image_to_base64(os.path.join(image_path, f)) for f in image_path_arr]
    else:
        base64_images = [encode_image_to_base64(os.path.join(image_path, f)) for f in image_path_arr[:-1]]

    # Delegate to LLM client which routes to the correct backend
    return llm_client.chat_with_images(model_name=model_name, prompt=prompt, images=base64_images, include_test=include_test, temp=temp, max_tokens=max_tokens)


def llm_inference_stage2(model_name: str, test_image_file: str, prompt: str, temp: float = 0.0, max_tokens: int = 3000, num_ctx: Optional[int] = None) -> Any:
    """Inference for a single test image using the selected model."""
    test_image_b64 = encode_image_to_base64(test_image_file)

    # When an image is present prefer the multimodal path
    return llm_client.chat_with_images(model_name=model_name, prompt=prompt, images=[test_image_b64], include_test=False, temp=temp, max_tokens=max_tokens)
