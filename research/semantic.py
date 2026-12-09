"""Local multilingual E5 embeddings using a fixed, verified CPU ONNX model.

No network request is made during upload, retrieval or inference. The explicit
server.app.semantic_index CLI installs the two pinned public model assets.
"""

from functools import lru_cache
from pathlib import Path
import os
import hashlib
import threading

MODEL_VERSION = "multilingual-e5-small-q8-761b726-v1"
MODEL_REPOSITORY = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
FILES = {
    "model_quantized.onnx": ("onnx/model_quantized.onnx", 118308185, "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    "tokenizer.json": ("tokenizer.json", 17082730, "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}
_lock = threading.RLock()


def enabled():
    return os.getenv("PAPERPILOT_SEMANTIC_RETRIEVAL", "true").casefold() not in {"0", "false", "off"}


def model_directory():
    root = Path(__file__).resolve().parents[1]
    return Path(os.getenv("PAPERPILOT_EMBEDDING_DIR", str(root / "data" / "models" / "multilingual-e5-small-q8")))


def available():
    return enabled() and all((model_directory() / name).is_file() and (model_directory() / name).stat().st_size == data[1] for name, data in FILES.items())


class Encoder:
    def __init__(self, directory):
        # Verify once at load time, never trust size alone for model assets.
        for name, (_, size, digest) in FILES.items():
            path = directory / name
            if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Local embedding model checksum mismatch")
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model_quantized.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

    def encode(self, texts, *, query=False):
        import numpy as np
        results = []
        with _lock:
            for start in range(0, len(texts), 8):
                tokens = self.tokenizer.encode_batch([("query: " if query else "passage: ") + text for text in texts[start:start + 8]])
                ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
                mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
                inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
                hidden = self.session.run(None, {k: inputs[k] for k in [i.name for i in self.session.get_inputs()]})[0]
                expanded = mask[..., None]
                pooled = (hidden * expanded).sum(axis=1) / np.maximum(expanded.sum(axis=1), 1)
                pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                results.extend(pooled.astype(np.float32))
        return np.asarray(results, dtype=np.float32)


@lru_cache(maxsize=2)
def get_encoder(directory: str = ""):
    if not available():
        return None
    return Encoder(Path(directory) if directory else model_directory())


@lru_cache(maxsize=256)
def query_vector(query: str, directory: str):
    encoder = get_encoder(directory)
    return encoder.encode([query], query=True)[0] if encoder else None
