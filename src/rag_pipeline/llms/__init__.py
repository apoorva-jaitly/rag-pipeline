"""LLM providers. All implement generate(prompt) -> str."""

from rag_pipeline.llms.base import BaseLLM


def get_llm(config) -> BaseLLM:
    """Factory. Returns the LLM named in config.llm."""
    name = config.llm.lower()
    if name == "extractive":
        from rag_pipeline.llms.extractive import ExtractiveAnswerer
        return ExtractiveAnswerer()
    if name == "openai":
        from rag_pipeline.llms.openai_llm import OpenAILLM
        return OpenAILLM(model=config.openai_chat_model)
    if name == "anthropic":
        from rag_pipeline.llms.anthropic_llm import AnthropicLLM
        return AnthropicLLM(model=config.anthropic_model)
    if name == "ollama":
        from rag_pipeline.llms.ollama_llm import OllamaLLM
        return OllamaLLM(model=config.ollama_model, host=config.ollama_host)
    raise ValueError(f"Unknown LLM: {config.llm}")
