"""A non-neural fallback answerer: returns the most relevant sentences.

This keeps the pipeline fully functional offline and gives a deterministic
baseline for testing retrieval quality in isolation, without confounding it
with generation quality. Separating those two failure modes is one of the
most useful debugging techniques in RAG systems.
"""

import re

from rag_pipeline.llms.base import BaseLLM

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


class ExtractiveAnswerer(BaseLLM):
    def generate(self, prompt: str, system: str = "") -> str:
        question = self._extract_question(prompt)
        q_tokens = set(_TOKEN.findall(question.lower()))

        # Score only the context section; the question line and the trailing
        # instruction would otherwise match themselves perfectly.
        context = prompt.split("\nQuestion:", 1)[0]

        scored = []
        for sentence in _SENTENCE_END.split(context):
            s_tokens = set(_TOKEN.findall(sentence.lower()))
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens) / (len(q_tokens) or 1)
            scored.append((overlap, sentence.strip()))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        best = [s for score, s in scored[:3] if score > 0]
        if not best:
            return "I could not find an answer in the indexed documents."
        return (
            "Most relevant passages (extractive mode, no LLM configured):\n\n"
            + "\n\n".join(f"- {s}" for s in best)
        )

    @staticmethod
    def _extract_question(prompt: str) -> str:
        for line in prompt.splitlines():
            if line.lower().startswith("question:"):
                return line.split(":", 1)[1]
        return prompt
