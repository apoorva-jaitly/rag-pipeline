"""Anthropic Claude provider.

Install: pip install anthropic
Requires ANTHROPIC_API_KEY in the environment.
Docs: https://docs.claude.com/en/api/overview
"""

from rag_pipeline.llms.base import SYSTEM_PROMPT, BaseLLM


class AnthropicLLM(BaseLLM):
    def __init__(self, model: str = "claude-sonnet-4-5", max_tokens: int = 1024):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError("anthropic is not installed. Run: pip install anthropic") from exc
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")
