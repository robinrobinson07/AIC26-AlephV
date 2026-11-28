from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from source.pipeline.search.index import diversify_candidates, exact_topk_chunked
from data_processing.text import normalize_text


@dataclass
class F:
    video_id: str
    scene_id: str


def test_exact_topk_chunked_cpu():
    emb = np.asarray([[1, 0], [0.8, 0.2], [0, 1], [-1, 0]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids, scores = exact_topk_chunked(emb, np.asarray([1, 0], dtype=np.float32), 2, device="cpu", chunk_size=1024)
    assert ids.tolist() == [0, 1]
    assert scores[0] > scores[1]


def test_diversification_uses_video_plus_scene_and_soft_video_cap():
    frames = [
        F("A", "0"), F("A", "0"), F("A", "1"), F("A", "2"),
        F("B", "0"), F("B", "1"), F("C", "0"),
    ]
    ids = list(range(len(frames)))
    scores = [1.0 - i * 0.01 for i in ids]
    out = diversify_candidates(ids, scores, frames, top_k=5, max_per_scene=1, max_per_video=2)
    out_ids = [x[0] for x in out]
    # A/scene0 occurs once despite two high-scoring frames.
    assert sum(1 for i in out_ids if frames[i].video_id == "A" and frames[i].scene_id == "0") == 1
    # First pass prevents A from monopolizing the result list.
    assert {frames[i].video_id for i in out_ids[:4]} >= {"A", "B"}
    assert len(out) == 5


def test_normalize_vietnamese_text():
    assert normalize_text("BỆNH VIỆN Chợ Rẫy!") == "benh vien cho ray"


def test_completed_embeddings_release_windows_work_file(tmp_path, monkeypatch):
    from PIL import Image

    from source.pipeline.schema import KeyframeRecord, write_jsonl
    from data_processing.visual.embeddings import SigLIP2Encoder, extract_siglip2

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (8, 8)).save(image_path)
    frame = KeyframeRecord(0, "frame", "video", "scene", 0, 0.0, str(image_path))
    manifest = tmp_path / "keyframes.jsonl"
    write_jsonl(manifest, [frame.to_dict()])
    monkeypatch.setattr(SigLIP2Encoder, "encode_images", lambda self, images: np.array([[1.0, 0.0]]))

    output = tmp_path / "siglip2.npy"
    embeddings = extract_siglip2(manifest, output, tmp_path / "siglip2.meta.json", device="cpu")
    np.testing.assert_array_equal(embeddings, [[1.0, 0.0]])
    del embeddings
    assert not output.with_suffix(".work.npy").exists()
    assert not output.with_suffix(".progress.json").exists()
