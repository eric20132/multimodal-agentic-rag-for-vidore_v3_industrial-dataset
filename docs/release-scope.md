# v0.1 release scope

The public release focuses on page-level document retrieval: text and visual
baselines, RRF, visual rerankers, official evaluator replay and latency analysis.
It includes the implementation, CPU tests, frozen configuration, numeric reports
and top-50 ranked corpus IDs needed to inspect the reported results.

The following stay local and are excluded from the current release tree:

- `.env`, tokens and local tool configuration.
- `data/`: downloaded PDFs/Parquet, page images, embeddings, checkpoints, caches,
  full raw payloads and transient experiment output.
- Model weights such as GGUF, safetensors and PyTorch checkpoints.
- Virtual environments, IDE settings, generated Python caches and OS files.
- Exploratory Glimmer generation, OpenRouter/Gemini clients, transcription/Judge
  experiments and incomplete Voyage experiments, with their dedicated docs/tests.
- The introductory Hello World and Modal getting-started examples.

Exploratory files were removed from Git tracking, not deleted from the original
working directory. Future work can bring selected experiments back with a clear
evaluation protocol. Retrieval no longer imports the Glimmer generation runtime:
packed-index helpers live in `scripts/packed_index.py`.

This is a release of the existing repository, preserving its development history.
Earlier commits can still contain exploratory code and documentation. `.gitignore`
does not erase Git history. Public reports intentionally omit dataset text,
reference answers, PDF images and personal workspace paths. A credential-pattern
scan found no matching credentials in the scanned history; it is not a guarantee
that every possible sensitive value has been detected.

The original 57 heldout questions have been used for final evaluation. They must
not be presented as an untouched test set in future tuning. v0.1 does not claim
validated answer-generation quality, an agent loop, a production endpoint or a
new leaderboard record.
