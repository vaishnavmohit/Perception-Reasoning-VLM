"""
Small wrapper around different LLM backends (OpenAI/Gemini/Mistral/Ollama).
This intentionally lazily imports provider SDKs so the module can be imported in
environments where some providers are not installed.

Public surface:
- class LLMClient
    - chat_with_images(model_name, prompt, images, include_test=False, temp=0.0, max_tokens=3000)
    - text_chat(model_name, messages_or_system_user, temp=0.0, max_tokens=3000)

The wrapper returns the raw provider response content to preserve existing
project behavior; downstream callers may parse it further.
"""
from __future__ import annotations
import base64
from io import BytesIO
from pathlib import Path
from typing import List, Any, Optional

from utils.env import load_env


class LLMClient:
    def __init__(self, dotenv_path: Optional[Path] = None):
        # Load keys (will raise if missing)
        dotenv_path = dotenv_path or (Path(__file__).resolve().parent.parent / 'env' / '.env')
        env = load_env(required_keys=["OPENAI_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY"], dotenv_path=dotenv_path)
        self.openai_key = env.get("OPENAI_API_KEY")
        self.gemini_key = env.get("GEMINI_API_KEY")
        self.mistral_key = env.get("MISTRAL_API_KEY")

        # lazy clients
        self._openai_client = None
        self._gemini_client = None
        self._mistral_client = None
        self._ollama = None

    # --- provider initializers ---
    def _ensure_openai(self):
        if self._openai_client is None:
            try:
                import openai
                from openai import OpenAI
            except Exception as e:
                raise RuntimeError("OpenAI SDK is not available: " + str(e))
            openai.api_key = self.openai_key
            self._openai_client = OpenAI(api_key=self.openai_key)
        return self._openai_client

    def _ensure_gemini(self):
        if self._gemini_client is None:
            try:
                import google.generativeai as genai_image
                from google import genai
            except Exception as e:
                raise RuntimeError("Google GenAI SDK is not available: " + str(e))
            genai_image.configure(api_key=self.gemini_key)
            self._gemini_client = genai.Client(api_key=self.gemini_key)
        return self._gemini_client

    def _ensure_mistral(self):
        if self._mistral_client is None:
            try:
                from mistralai import Mistral
            except Exception as e:
                raise RuntimeError("Mistral SDK is not available: " + str(e))
            self._mistral_client = Mistral(api_key=self.mistral_key)
        return self._mistral_client

    def _ensure_ollama(self):
        if self._ollama is None:
            try:
                import ollama
            except Exception as e:
                raise RuntimeError("Ollama SDK not available: " + str(e))
            self._ollama = ollama
        return self._ollama

    # --- helpers ---
    @staticmethod
    def _b64_to_pil(b64_string: str) -> Any:
        # Accept either raw base64 or data URI 'data:image/...;base64,...'
        if b64_string.startswith("data:"):
            b64_string = b64_string.split(",", 1)[1]
        raw = base64.b64decode(b64_string)
        # Lazy import PIL to avoid import-time dependency
        try:
            from PIL import Image
        except Exception as e:
            raise RuntimeError("Pillow (PIL) is required for image conversions: " + str(e))
        return Image.open(BytesIO(raw))

    # --- public methods ---
    def chat_with_images(self, model_name: str, prompt: str, images: List[str], include_test: bool = False, temp: float = 0.0, max_tokens: int = 3000) -> Any:
        """
        Send a multimodal chat request to the requested model.
        images is a list of base64-encoded image payloads (no data: prefix required but accepted).
        The return value mirrors the provider's response format.
        """
        name = model_name.lower()
        if 'gpt' in name:
            client = self._ensure_openai()
            # Build messages like previous code
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *[
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"}}
                            for b64 in images
                        ],
                    ],
                }
            ]
            response = client.chat.completions.create(model=model_name, messages=messages, temperature=temp, response_format={"type": "json_object"}, max_tokens=max_tokens)
            return response.choices[0].message.content

        elif 'gemini' in name:
            client = self._ensure_gemini()
            # Convert base64 strings to PIL images
            pil_images = [self._b64_to_pil(b64) for b64 in images]
            # Use genai client to generate
            try:
                from google.genai import types
                response = client.models.generate_content(model=model_name, config=types.GenerateContentConfig(max_output_tokens=max_tokens, temperature=temp, response_mime_type="application/json"), contents=[prompt, *pil_images])
                return response.text
            except Exception as e:
                raise

        elif 'pixtral' in name or 'mistral' in name:
            client = self._ensure_mistral()
            # Prepare messages similar to other providers
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *[
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"}}
                            for b64 in images
                        ],
                    ],
                }
            ]
            response = client.chat.complete(model=model_name, messages=messages, temperature=temp, response_format={"type": "json_object"}, max_tokens=max_tokens)
            return response.choices[0].message.content

        else:
            # Ollama or unknown local model path
            ollama = self._ensure_ollama()
            # Ollama expects images differently; callers should handle this, but we'll pass base64 as-is
            messages = [{"role": "user", "content": prompt, "images": images}]
            response = ollama.chat(model=model_name, messages=messages)
            return response.message.content

    def text_chat(self, model_name: str, messages: Optional[list] = None, system_prompt: Optional[str] = None, user_prompt: Optional[str] = None, temp: float = 0.0, max_tokens: int = 3000) -> Any:
        name = model_name.lower()
        if 'gpt' in name:
            client = self._ensure_openai()
            if messages is None:
                if system_prompt is None:
                    messages = [{"role": "user", "content": user_prompt}]
                else:
                    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
            response = client.chat.completions.create(model=model_name, messages=messages, temperature=temp, max_tokens=max_tokens)
            return response.choices[0].message.content

        elif 'gemini' in name:
            client = self._ensure_gemini()
            from google.genai import types
            contents = []
            if system_prompt:
                contents.append(system_prompt)
            if user_prompt:
                contents.append(user_prompt)
            if messages:
                contents.extend(messages)
            response = client.models.generate_content(model=model_name, config=types.GenerateContentConfig(system_instruction=system_prompt or "", max_output_tokens=max_tokens, temperature=temp, response_mime_type="application/json"), contents=contents)
            return response.text

        elif 'pixtral' in name or 'mistral' in name:
            client = self._ensure_mistral()
            # Use mistral chat.complete for text
            messages_payload = messages or ([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}] if system_prompt or user_prompt else [])
            response = client.chat.complete(model=model_name, messages=messages_payload, temperature=temp, response_format={"type": "json_object"}, max_tokens=max_tokens)
            return response.choices[0].message.content

        else:
            # Ollama text chat
            ollama = self._ensure_ollama()
            messages_payload = messages or ([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}] if system_prompt or user_prompt else [])
            response = ollama.chat(model=model_name, messages=messages_payload)
            return response.message.content
