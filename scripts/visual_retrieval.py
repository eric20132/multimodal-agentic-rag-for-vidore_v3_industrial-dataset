"""Shared ColQwen2 encoding, exact late interaction, and rank fusion utilities."""

import json
import math
from pathlib import Path

import numpy as np
import pymupdf
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "vidore/colqwen2-v1.0-hf"
REVISION = "ddc07d2317c80f75fc742b7362ee9ad1912908f9"
FILES = ["config.json", "preprocessor_config.json", "processor_config.json",
         "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json",
         "vocab.json", "merges.txt", "added_tokens.json", "chat_template.json",
         "chat_template.jinja", "model.safetensors"]
INDEX_DIR = PROJECT_ROOT / "data/embeddings/colqwen2/native_pages"
DPI = 144


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_encoder():
    """Use the official native processor's image prompt and Query prefix unchanged."""
    from huggingface_hub import snapshot_download
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor

    if not torch.backends.mps.is_available():
        raise ValueError("This local configuration requires Apple MPS")
    snapshot = Path(snapshot_download(repo_id=MODEL_ID, revision=REVISION,
                                     cache_dir=PROJECT_ROOT / "data/models/hf_cache",
                                     allow_patterns=FILES, local_files_only=True))
    processor = ColQwen2Processor.from_pretrained(snapshot, local_files_only=True)
    # BF16 is the checkpoint's native precision; supported by this macOS/MPS setup.
    model = ColQwen2ForRetrieval.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", weights_only=True,
    ).to("mps").eval()
    return model, processor


def render_page(pdf_path: Path, page_index: int) -> Image.Image:
    """Render the original PDF, without OCR or benchmark corpus images."""
    with pymupdf.open(pdf_path) as pdf:
        pixmap = pdf[page_index].get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def validate_multivector(array: np.ndarray) -> None:
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != 128:
        raise ValueError(f"Expected nonempty token-by-128 matrix, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite visual embedding")
    # Native BF16 normalization is approximate; do not silently re-normalize it.
    if not np.allclose(np.linalg.norm(array.astype(np.float32), axis=1), 1, atol=0.03):
        raise ValueError("Unexpected visual token-vector norms")


def encode_multivector(model, processor, *, image=None, text=None) -> np.ndarray:
    if (image is None) == (text is None):
        raise ValueError("Provide exactly one image or text")
    inputs = (processor(images=[image], return_tensors="pt") if image is not None
              else processor(text=[text], return_tensors="pt"))
    inputs = inputs.to("mps")
    with torch.inference_mode():
        output = model(**inputs, use_cache=False).embeddings[0]
        valid = inputs["attention_mask"][0].bool()
        array = output[valid].float().cpu().numpy().astype(np.float16)
    validate_multivector(array)
    return array


def maxsim(queries: list[np.ndarray], page: np.ndarray) -> np.ndarray:
    """Exact sum over query tokens of their maximum dot product with any page token."""
    document = page.astype(np.float32)
    return np.array([(query.astype(np.float32) @ document.T).max(axis=1).sum()
                     for query in queries], dtype=np.float32)


def padded_queries(queries: list[np.ndarray], device: str) -> torch.Tensor:
    """Pad query vectors only; zero query rows contribute exactly zero to MaxSim."""
    if not queries:
        raise ValueError("No query embeddings")
    return torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(query.astype(np.float32)) for query in queries], batch_first=True
    ).to(device)


def maxsim_batch(query_tensor: torch.Tensor, page: np.ndarray) -> np.ndarray:
    """Score all cached queries against one unpadded page with float32 arithmetic."""
    passage = torch.from_numpy(page.astype(np.float32)).to(query_tensor.device)
    with torch.inference_mode():
        similarities = query_tensor.reshape(-1, query_tensor.shape[-1]) @ passage.T
        token_max = similarities.amax(dim=-1).reshape(query_tensor.shape[:2])
        scores = token_max.sum(dim=-1).cpu().numpy()
    return scores


def reciprocal_rank_fusion(rankings: list[list[int]], top_k: int = 50,
                           smoothing: int = 60,
                           weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Weighted RRF; omitted weights preserve the existing equal-weight behavior."""
    if smoothing < 0 or top_k < 1:
        raise ValueError("Invalid RRF settings")
    if not rankings and weights is None:
        return []
    if weights is None:
        weights = [1.0] * len(rankings)
    if (len(weights) != len(rankings) or any(not math.isfinite(w) or w < 0 for w in weights)
            or not any(w > 0 for w in weights)):
        raise ValueError("RRF weights must match the lists, be finite and nonnegative, and include a positive weight")
    scores = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if len(ranking) != len(set(ranking)):
            raise ValueError("RRF input contains duplicate pages")
        if weight == 0:
            continue
        for rank, corpus_id in enumerate(ranking, 1):
            scores[corpus_id] = scores.get(corpus_id, 0.0) + weight / (smoothing + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
