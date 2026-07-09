"""The LLM interface: one method, generate."""

from abc import ABC, abstractmethod

SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly from the provided context. "
    "If the context does not contain the answer, say you do not know. "
    "Cite the source file names you used."
)


def build_prompt(question: str, context_blocks: list) -> str:
    """Assemble the grounded prompt shared by every provider.

    Context blocks are numbered and labeled with their source so the model
    can cite them, and so hallucination is easy to spot in review.
    """
    context = "\n\n".join(
        f"[{i + 1}] (source: {source})\n{text}" for i, (source, text) in enumerate(context_blocks)
    )
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )


class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> str: ...
