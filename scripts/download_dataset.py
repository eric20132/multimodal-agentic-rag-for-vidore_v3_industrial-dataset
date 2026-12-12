from huggingface_hub import snapshot_download

REPO_ID = "vidore/vidore_v3_industrial"

REVISION = "233d20721f4deb392a09a86cca01761adbc91157"

DATA_DIR = "data/vidore_v3_industrial"


def main():
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=DATA_DIR,
        allow_patterns=[
            "pdfs/*",
            "corpus/*",
            "queries/*",
            "qrels/*",
            "documents_metadata/*",
            "README.md",
        ],
    )


if __name__ == "__main__":
    main()