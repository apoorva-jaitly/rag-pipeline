"""Ollama provider for fully local generation. Uses only the standard library.

Install Ollama from https://ollama.com then: ollama pull llama3.2
No API key, no cost, data never leaves the machine.
"""

import json
import urllib.request

from rag_pipeline.llms.base import SYSTEM_PROMPT, BaseLLM


class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "system": system,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except OSError as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self.host}. Is it running? (ollama serve)"
            ) from exc
        return body.get("response", "")
