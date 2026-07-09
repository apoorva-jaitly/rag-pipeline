"""Command line interface.

Usage:
    rag ingest <path>          Index a file or directory
    rag query "<question>"     Ask one question against the saved index
    rag chat                   Interactive loop with cache stats
"""

import argparse
import sys

from rag_pipeline.config import Config
from rag_pipeline.pipeline import RAGPipeline


def _print_answer(answer) -> None:
    print(f"\n{answer.text}\n")
    if answer.sources:
        print("Sources:")
        for source in answer.sources:
            print(f"  - {source}")
    flags = []
    if answer.cached:
        flags.append("cache hit")
    flags.append(f"intent={answer.intent}")
    print(f"\n[{' | '.join(flags)}] {answer.timings.summary()}")


def cmd_ingest(args) -> int:
    pipeline = RAGPipeline(Config())
    count = pipeline.ingest(args.path)
    if count == 0:
        print(f"No supported documents found under {args.path}")
        return 1
    pipeline.save()
    print(f"Indexed {count} chunks from {args.path} into {pipeline.config.index_path}/")
    return 0


def cmd_query(args) -> int:
    pipeline = RAGPipeline(Config())
    pipeline.load()
    _print_answer(pipeline.query(args.question))
    return 0


def cmd_chat(args) -> int:
    pipeline = RAGPipeline(Config())
    pipeline.load()
    print("Interactive RAG chat. Type 'exit' to quit, 'stats' for cache stats.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        if question.lower() == "stats":
            stats = pipeline.cache.stats
            print(
                f"cache: {stats.hits} hits, {stats.misses} misses, "
                f"hit rate {stats.hit_rate:.0%}"
            )
            continue
        _print_answer(pipeline.query(question))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Provider-agnostic RAG pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a file or directory")
    p_ingest.add_argument("path")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask one question")
    p_query.add_argument("question")
    p_query.set_defaults(func=cmd_query)

    p_chat = sub.add_parser("chat", help="Interactive chat loop")
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
