"""
Runs a suite of test queries against the RAG chain and prints the answers.
Useful for verifying the system works end-to-end before demoing.

Usage:
    python scripts/test_queries.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from src.rag.chain import FootballRAGChain

TEST_QUERIES = [
    "Which player had the highest xT across all matches?",
    "How did Erling Haaland perform in the match against Liverpool?",
    "Compare Mohamed Salah and Cole Palmer's season stats.",
    "Which team had the best pressing intensity (PPDA) across all games?",
    "What tactical system does Arsenal use and how effective has it been?",
]


def main():
    print("Initialising RAG chain…\n")
    chain = FootballRAGChain()

    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"{'='*70}")
        print(f"Query {i}: {query}")
        print("-" * 70)
        result = chain.chat(query)
        print(f"Answer:\n{result.answer}")
        print(f"\nSources used: {len(result.sources)}")
        for src in result.sources:
            meta = src["metadata"]
            print(f"  · [{meta.get('chunk_type')}] {meta.get('player_name', meta.get('home_team', ''))} — {meta.get('date', meta.get('season', ''))}")
        print()


if __name__ == "__main__":
    main()
