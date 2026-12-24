"""Validated packed EVIE index storage, independent of generation runtimes."""

import hashlib
import json
from pathlib import Path

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def build_packed(root):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from evie_pilot import read_array

    root = Path(root)
    state = json.loads((root / "manifest.json").read_text())
    if state["status"] != "complete" or digest_file(root / "inputs.json") != state["input_sha256"]:
        raise ValueError("Invalid source index")
    records = [json.loads(line) for line in (root / "pages.jsonl").read_text().splitlines()]
    if len(records) != 5244:
        raise ValueError("Incomplete full corpus")
    directory = root / "packed-v1"
    directory.mkdir(exist_ok=True)
    metadata = directory / "manifest.json"
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["source_sha256"] != state["input_sha256"] or saved["records_sha256"] != digest_file(root / "pages.jsonl"):
            raise ValueError("Packed index differs from source")
        if digest_file(directory / "vectors.npy") != saved["vectors_sha256"]:
            raise ValueError("Packed index checksum failed")
        return saved
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + r["shape"][0])
    temporary = directory / "vectors.building.npy"
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(offsets[-1], 2048))

    def read(r):
        raw = (root / "pages" / f"{r['page']['corpus_id']}.npy").read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["vector_sha256"] or r["input_sha256"] != state["input_sha256"]:
            raise ValueError("Source page checksum differs")
        values = read_array(raw)
        if list(values.shape) != r["shape"]:
            raise ValueError("Source page shape differs")
        return values
    with ThreadPoolExecutor(max_workers=128) as pool:
        for start in range(0, len(records), 128):
            for i, values in enumerate(pool.map(read, records[start:start + 128]), start):
                array[offsets[i]:offsets[i + 1]] = values
            print(f"CPU packing: {min(start + 128, len(records))}/5244", flush=True)
    array.flush()
    del array
    temporary.replace(directory / "vectors.npy")
    saved = {"source_sha256": state["input_sha256"], "records_sha256": digest_file(root / "pages.jsonl"),
             "vectors_sha256": digest_file(directory / "vectors.npy"), "offsets": offsets,
             "page_count": 5244, "dimension": 2048, "dtype": "float16"}
    metadata.write_text(json.dumps(saved) + "\n")
    return saved

def load_packed_pages(root, records, source_hash):
    import numpy as np
    directory = Path(root) / "packed-v1"
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["source_sha256"] != source_hash or meta["records_sha256"] != digest_file(Path(root) / "pages.jsonl"):
        raise ValueError("Packed metadata mismatch")
    if digest_file(directory / "vectors.npy") != meta["vectors_sha256"]:
        raise ValueError("Packed vectors checksum mismatch")
    values = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
    offsets = meta["offsets"]
    expected = [0]
    for r in records:
        expected.append(expected[-1] + r["shape"][0])
    if offsets != expected or values.shape != (expected[-1], 2048) or values.dtype != np.float16:
        raise ValueError("Packed shape/offset mismatch")
    for start in range(0, len(records), 16):
        yield [np.array(values[offsets[i]:offsets[i + 1]], copy=True) for i in range(start, min(start + 16, len(records)))]
