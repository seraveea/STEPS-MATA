"""HTTP client for a vLLM OpenAI-compatible server (replaces local transformers pipeline)."""

import json
import subprocess
from typing import Any, Optional

import requests
from transformers import AutoTokenizer

try:
    from utils import strip_model_thinking
except ImportError:
    from scripts.utils import strip_model_thinking


from paths_config import hf_cache, model_path

HF_CACHE = str(hf_cache())


def _default_tokenizer_path(model: str) -> str:
    name = model.lower()
    if "qwen3-32" in name or "qwen3_32" in name:
        return str(model_path("qwen3_32b"))
    if "qwen" in name:
        return str(model_path("qwen3_8b"))
    if "70b" in name:
        return str(model_path("llama3_70b_instruct"))
    return str(model_path("llama3_8b_instruct"))


def _should_disable_thinking(model: str, explicit: Optional[bool]) -> bool:
    if explicit is not None:
        return explicit
    return "qwen" in model.lower()


class VllmClient:
    """Call vLLM via /v1/chat/completions (same payload as curl)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "meta-llama-3-8b-instruct",
        tokenizer_path: Optional[str] = None,
        max_tokens: int = 2000,
        temperature: float = 0.1,
        top_p: float = 0.9,
        timeout: int = 600,
        disable_thinking: Optional[bool] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.disable_thinking = _should_disable_thinking(model, disable_thinking)
        if tokenizer_path is None:
            tokenizer_path = _default_tokenizer_path(model)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    def _chat_payload(self, messages, max_tokens=None, stop=None) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if stop:
            payload["stop"] = stop
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _finalize_content(self, content: str) -> str:
        if self.disable_thinking:
            return strip_model_thinking(content)
        return content

    def chat(self, messages, max_tokens=None, stop=None):
        url = f"{self.base_url}/chat/completions"
        payload = self._chat_payload(messages, max_tokens=max_tokens, stop=stop)
        response = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        if not content.strip() and message.get("reasoning_content"):
            content = message["reasoning_content"]
        return self._finalize_content(content)

    def chat_curl(self, messages, max_tokens=None):
        """Same request as chat(), implemented with curl subprocess."""
        url = f"{self.base_url}/chat/completions"
        payload = self._chat_payload(messages, max_tokens=max_tokens)
        proc = subprocess.run(
            [
                "curl", "-s", "-X", "POST", url,
                "-H", "Content-Type: application/json",
                "-d", json.dumps(payload),
            ],
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=True,
        )
        content = json.loads(proc.stdout)["choices"][0]["message"]["content"]
        return self._finalize_content(content)

    # Legacy pipeline(__call__) interface for code paths that pass a rendered prompt string.
    def __call__(self, prompt: str, max_new_tokens: int = 2000, **kwargs: Any) -> list[dict]:
        url = f"{self.base_url}/completions"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_new_tokens,
        }
        response = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=self.timeout,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["text"]
        return [{"generated_text": prompt + self._finalize_content(text)}]


def vllm_instance(args) -> VllmClient:
    model = getattr(args, "vllm_model", "meta-llama-3-8b-instruct")
    disable_thinking = getattr(args, "vllm_disable_thinking", None)
    return VllmClient(
        base_url=getattr(args, "vllm_base_url", "http://127.0.0.1:8000/v1"),
        model=model,
        tokenizer_path=getattr(args, "vllm_tokenizer_path", None),
        max_tokens=int(getattr(args, "vllm_max_tokens", 2000)),
        temperature=float(getattr(args, "vllm_temperature", 0.1)),
        top_p=float(getattr(args, "vllm_top_p", 0.9)),
        timeout=int(getattr(args, "vllm_timeout", 600)),
        disable_thinking=disable_thinking,
    )
