"""OpenAI chat completion provider.

Install: pip install openai
Requires OPENAI_API_KEY in the environment.
"""

from rag_pipeline.llms.base import SYSTEM_PROMPT, BaseLLM


class OpenAILLM(BaseLLM):
    def __init__(self, model: str = "gpt-4o-mini", max_tokens: int = 1024):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("openai is not installed. Run: pip install openai") from exc
        self.client = OpenAI()
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""
