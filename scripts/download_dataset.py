"""Download the pinned dataset; metadata-only mode supports CPU ranking replay."""

import argparse

from huggingface_hub import snapshot_download

REPO_ID = "vidore/vidore_v3_industrial"

REVISION = "233d20721f4deb392a09a86cca01761adbc91157"

DATA_DIR = "data/vidore_v3_industrial"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="Download queries, qrels and document metadata without PDFs or page images")
    args = parser.parse_args()
    patterns = ["queries/*", "qrels/*", "documents_metadata/*", "README.md"]
    if not args.metadata_only:
        patterns += ["pdfs/*", "corpus/*"]
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=DATA_DIR,
        allow_patterns=patterns,
    )


if __name__ == "__main__":
    main()
