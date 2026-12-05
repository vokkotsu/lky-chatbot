"""Thin CLI wrapper for corpus ingestion."""

from src.ingestion.indexer import ingest_documents


def main() -> None:
    """Run ingestion using the configured data and Chroma paths."""
    ingest_documents()


if __name__ == "__main__":
    main()
