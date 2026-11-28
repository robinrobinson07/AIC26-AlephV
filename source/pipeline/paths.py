from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelinePaths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw_videos(self) -> Path:
        # AIC archives have used both `videos` and nested source folders.  The
        # CLI accepts an override, this is only the default.
        return self.data / "videos"

    @property
    def derived(self) -> Path:
        current = self.data / "derived"
        archived = self.data / "v10"
        if archived.is_dir() and not current.exists():
            return archived
        return current

    @property
    def shots(self) -> Path:
        return self.derived / "shots"

    @property
    def keyframes(self) -> Path:
        return self.derived / "keyframes"

    @property
    def thumbnails(self) -> Path:
        return self.derived / "thumbnails"

    @property
    def processed(self) -> Path:
        return self.derived / "processed"


    @property
    def videos_catalog(self) -> Path:
        return self.processed / "videos.jsonl"

    @property
    def scene_manifest(self) -> Path:
        return self.processed / "scenes.jsonl"

    @property
    def keyframe_manifest(self) -> Path:
        return self.processed / "keyframes.jsonl"

    @property
    def siglip_embeddings(self) -> Path:
        return self.processed / "siglip2.npy"

    @property
    def siglip_context_embeddings(self) -> Path:
        return self.processed / "siglip2_context.npy"

    @property
    def siglip_meta(self) -> Path:
        return self.processed / "siglip2.meta.json"


    @property
    def siglip_completed_videos(self) -> Path:
        return self.processed / "siglip2.completed_videos.json"

    @property
    def objects(self) -> Path:
        return self.processed / "objects_yolo11x.jsonl"

    @property
    def object_vocab(self) -> Path:
        return self.processed / "objects_yolo11x_vocab.json"

    @property
    def ocr(self) -> Path:
        """Legacy normalized OCR sidecar path kept for CLI compatibility."""
        return self.processed / "ocr.jsonl"

    @property
    def ocr_full(self) -> Path:
        """Frozen canonical OCR artifact for all keyframes."""
        current = self.processed / "ocr_full.jsonl"
        archived = self.processed / "ocr_v10_full.jsonl"
        if archived.is_file() and not current.exists():
            return archived
        return current

    @property
    def ocr_search(self) -> Path:
        """Production lexical + trigram OCR search index."""
        return self.processed / "ocr_search" / "ocr_search.sqlite"

    @property
    def captions(self) -> Path:
        return self.processed / "captions.jsonl"

    @property
    def transcripts(self) -> Path:
        return self.processed / "transcript_segments.jsonl"

    def ensure(self) -> None:
        for p in (self.derived, self.shots, self.keyframes, self.thumbnails, self.processed):
            p.mkdir(parents=True, exist_ok=True)
