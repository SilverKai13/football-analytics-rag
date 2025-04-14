"""
One-shot script to build the ChromaDB vector store from the data/ directory.

Usage:
    python scripts/ingest_data.py
    python scripts/ingest_data.py --reset   # wipe and rebuild
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from src.embeddings.vectorstore import collection_stats, ingest_chunks, reset_collection
from src.ingestion.chunker import build_chunks
from src.ingestion.loader import load_matches, load_player_profiles


def main():
    parser = argparse.ArgumentParser(description="Ingest football data into ChromaDB")
    parser.add_argument("--reset", action="store_true", help="Wipe collection before ingesting")
    args = parser.parse_args()

    if args.reset:
        print("Resetting ChromaDB collection…")
        try:
            reset_collection()
            print("Collection reset.")
        except Exception as e:
            print(f"Reset skipped (collection may not exist): {e}")

    print("Loading data…")
    matches = load_matches()
    players = load_player_profiles()
    print(f"  Loaded {len(matches)} matches, {len(players)} player profiles")

    print("Building chunks…")
    chunks = build_chunks(matches, players)
    print(f"  Built {len(chunks)} chunks")

    print("Embedding and storing in ChromaDB…")
    count = ingest_chunks(chunks)
    print(f"  Stored {count} chunks")

    stats = collection_stats()
    print(f"\nDone. Collection stats: {stats}")


if __name__ == "__main__":
    main()
