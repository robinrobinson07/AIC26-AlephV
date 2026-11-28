from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from data_processing.video.keyframes import load_keyframes
from source.pipeline.schema import file_sha256


DEFAULT_SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
DEFAULT_TEXT_MAX_LENGTH = 64


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


class SigLIP2Encoder:
    """Lazy adapter for the SigLIP2 checkpoint used by the pipeline.

    The repository name contains ``siglip2`` but this fixed-resolution
    checkpoint currently declares ``model_type=siglip``.  Loading through
    ``AutoModel`` is therefore intentional: it lets the checkpoint config select
    the correct architecture.  Text uses ``AutoTokenizer`` directly because
    Transformers 4.57.1 does not export ``Siglip2Tokenizer`` at top level for
    this environment.

    Search defaults to CPU model inference so a 4.5 GB checkpoint does not try
    to fit on a small local GPU; the embedding-matrix scan can still run on CUDA.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_SIGLIP2_MODEL,
        *,
        device: str | None = "cpu",
        dtype: str = "auto",
        text_max_length: int = DEFAULT_TEXT_MAX_LENGTH,
    ):
        self.model_name = str(model_name)
        self.device_name = device or "cpu"
        self.dtype_name = str(dtype)
        self.text_max_length = int(text_max_length)
        self._model = None
        self._tokenizer = None
        self._image_processor = None
        self._device = None

    def _resolve_dtype(self, torch, device):
        if self.dtype_name == "fp16":
            return torch.float16
        if self.dtype_name == "bf16":
            return torch.bfloat16
        if self.dtype_name == "fp32":
            return torch.float32
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel

        device = torch.device(self.device_name)
        dtype = self._resolve_dtype(torch, device)
        self._model = AutoModel.from_pretrained(self.model_name, dtype=dtype).to(device).eval()
        self._device = device

    def _ensure_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)

    def _ensure_image_processor(self):
        if self._image_processor is None:
            from transformers import AutoProcessor
            try:
                self._image_processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    use_fast=True,
                )
            except TypeError:
                self._image_processor = AutoProcessor.from_pretrained(self.model_name)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure_model()
        self._ensure_tokenizer()
        inputs = self._tokenizer(
            [str(x) for x in texts],
            padding="max_length",
            truncation=True,
            max_length=self.text_max_length,
            return_tensors="pt",
        )
        moved = {
            k: v.to(self._device)
            for k, v in inputs.items()
            if k in {"input_ids", "attention_mask"} and hasattr(v, "to")
        }
        if "input_ids" not in moved:
            raise RuntimeError(f"Tokenizer returned no input_ids: {list(inputs.keys())}")
        with torch.inference_mode():
            out = self._model.get_text_features(**moved)
            out = F.normalize(out.float(), dim=-1)
        return out.cpu().numpy().astype(np.float32, copy=False)

    def encode_images(self, images) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._ensure_model()
        self._ensure_image_processor()
        inputs = self._image_processor(images=list(images), return_tensors="pt")
        moved = {k: v.to(self._device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            out = self._model.get_image_features(**moved)
            out = F.normalize(out.float(), dim=-1)
        return out.cpu().numpy().astype(np.float32, copy=False)


def extract_siglip2(
    manifest_path: Path,
    output_path: Path,
    meta_path: Path,
    *,
    model_name: str = DEFAULT_SIGLIP2_MODEL,
    device: str | None = None,
    dtype: str = "auto",
    batch_size: int = 32,
    output_dtype: str = "float16",
    resume: bool = True,
) -> np.ndarray:
    """Encode local keyframe JPEGs with canonical row identity.

    This local extractor is retained for reproducibility.  The production AIC
    dataset was encoded on Kaggle directly from raw MP4s; either route must
    produce row ``i == global_frame_id i`` and L2-normalized vectors.
    """
    from PIL import Image
    import torch

    records = load_keyframes(manifest_path)
    if not records:
        raise ValueError("No keyframes to encode")
    manifest_sha256 = file_sha256(Path(manifest_path))
    for i, rec in enumerate(records):
        if rec.global_frame_id != i:
            raise ValueError(f"Canonical row identity broken at {i}: {rec.global_frame_id}")

    output_path = Path(output_path)
    meta_path = Path(meta_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_dtype = np.float16 if str(output_dtype).lower() in {"float16", "fp16"} else np.float32

    if resume and output_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arr = np.load(output_path, mmap_mode="r")
        if (
            arr.shape[0] == len(records)
            and str(meta.get("model_id", meta.get("model_name", ""))) == model_name
            and str(meta.get("manifest_sha256", manifest_sha256)) == manifest_sha256
        ):
            return arr
        del arr

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SigLIP2Encoder(model_name=model_name, device=device, dtype=dtype)

    progress_path = output_path.with_suffix(".progress.json")
    work_path = output_path.with_suffix(".work.npy")
    start = 0
    feature_dim = 0
    matrix = None
    if resume and progress_path.exists() and work_path.exists():
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            int(prog.get("rows", -1)) == len(records)
            and str(prog.get("model_id", "")) == model_name
            and str(prog.get("manifest_sha256", "")) == manifest_sha256
        ):
            start = int(prog.get("next_row", 0))
            feature_dim = int(prog.get("embedding_dim", 0) or 0)
            if feature_dim:
                matrix = np.lib.format.open_memmap(
                    work_path, mode="r+", dtype=target_dtype, shape=(len(records), feature_dim)
                )

    bs = max(1, int(batch_size))
    for a in range(start, len(records), bs):
        b = min(len(records), a + bs)
        images = []
        try:
            for rec in records[a:b]:
                images.append(Image.open(rec.image_path).convert("RGB"))
            feats = enc.encode_images(images)
        finally:
            for im in images:
                try:
                    im.close()
                except Exception:
                    pass
        if matrix is None:
            feature_dim = int(feats.shape[1])
            matrix = np.lib.format.open_memmap(
                work_path, mode="w+", dtype=target_dtype, shape=(len(records), feature_dim)
            )
        matrix[a:b] = feats.astype(target_dtype, copy=False)
        matrix.flush()
        progress_path.write_text(
            json.dumps(
                {
                    "rows": len(records),
                    "next_row": b,
                    "embedding_dim": feature_dim,
                    "model_id": model_name,
                    "manifest_sha256": manifest_sha256,
                    "normalization": "L2",
                    "row_identity": "row i == global_frame_id i",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if matrix is None:
        raise RuntimeError("No SigLIP2 embeddings produced")
    sample_idx = np.linspace(0, len(records) - 1, num=min(2048, len(records)), dtype=np.int64)
    norms = np.linalg.norm(np.asarray(matrix[sample_idx], dtype=np.float32), axis=1)
    if np.max(np.abs(norms - 1.0)) > 3e-3:
        raise ValueError("SigLIP2 output failed L2-normalization audit")

    final = np.lib.format.open_memmap(output_path, mode="w+", dtype=target_dtype, shape=matrix.shape)
    final[:] = matrix[:]
    final.flush()
    embedding_dim = int(matrix.shape[1])
    # Windows cannot unlink the checkpoint while a NumPy memory map still owns it.
    del matrix, final
    meta_path.write_text(
        json.dumps(
            {
                "version": "v10",
                "model_id": model_name,
                "rows": len(records),
                "embedding_dim": embedding_dim,
                "dtype": str(np.dtype(target_dtype)),
                "normalization": "L2",
                "row_identity": "row i == global_frame_id i",
                "manifest": str(Path(manifest_path)),
                "manifest_sha256": manifest_sha256,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for p in (progress_path, work_path):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    return np.load(output_path, mmap_mode="r")


def build_context_embeddings(
    manifest_path: Path,
    base_embeddings_path: Path,
    output_path: Path,
    *,
    alpha: float = 0.4,
    window: int = 2,
) -> np.ndarray:
    """Offline local temporal smoothing from VidAlign.

    v_context[i] = alpha*v[i] + (1-alpha)*mean(neighbors +/- window)
    followed by L2 normalization. Neighbors never cross video boundaries.
    """
    frames = load_keyframes(manifest_path)
    base = np.load(base_embeddings_path, mmap_mode="r")
    if len(frames) != base.shape[0]:
        raise ValueError("Manifest/embedding row mismatch")
    out = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=base.shape)
    by_video: Dict[str, List[int]] = defaultdict(list)
    for i, f in enumerate(frames):
        if f.global_frame_id != i:
            raise ValueError("global_frame_id must equal embedding row")
        by_video[f.video_id].append(i)
    alpha = float(alpha)
    window = max(0, int(window))
    for _, idxs in by_video.items():
        for pos, idx in enumerate(idxs):
            lo = max(0, pos - window)
            hi = min(len(idxs), pos + window + 1)
            neigh = [j for j in idxs[lo:hi] if j != idx]
            v = np.asarray(base[idx], dtype=np.float32)
            if neigh:
                m = np.asarray(base[np.asarray(neigh, dtype=np.int64)], dtype=np.float32).mean(axis=0)
                z = alpha * v + (1.0 - alpha) * m
            else:
                z = v
            z /= max(float(np.linalg.norm(z)), 1e-12)
            out[idx] = z
    out.flush()
    return np.load(output_path, mmap_mode="r")


def build_faiss(
    embeddings_path: Path,
    index_path: Path,
    *,
    mode: str = "flat",
    nlist: int = 4096,
    train_samples: int = 200000,
    seed: int = 1337,
) -> dict:
    """Build an inner-product FAISS index over L2-normalized embeddings.

    Modes:
    - flat: exact maximum-recall search (largest RAM footprint)
    - sq8: exact scan with 8-bit scalar quantization
    - ivf_sq8: IVF + 8-bit scalar quantization, matching the resource-aware
      direction used by PerceptionBrowser.
    """
    import faiss

    emb = np.load(embeddings_path, mmap_mode="r")
    if emb.ndim != 2:
        raise ValueError("Embeddings must be 2D")
    n, d = emb.shape
    mode = str(mode).lower()
    if mode == "flat":
        index = faiss.IndexFlatIP(d)
    elif mode == "sq8":
        index = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    elif mode == "ivf_sq8":
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFScalarQuantizer(quantizer, d, int(nlist), faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
        rng = np.random.default_rng(seed)
        size = min(int(train_samples), n)
        ids = rng.choice(n, size=size, replace=False) if size < n else np.arange(n)
        train = np.asarray(emb[ids], dtype=np.float32)
        index.train(train)
    else:
        raise ValueError("mode must be flat, sq8, or ivf_sq8")

    chunk = 32768
    for a in range(0, n, chunk):
        index.add(np.asarray(emb[a:a+chunk], dtype=np.float32))
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    meta = {"rows": int(n), "dim": int(d), "mode": mode, "nlist": int(nlist) if mode == "ivf_sq8" else None}
    index_path.with_suffix(index_path.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
