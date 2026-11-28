# Video processing

The competition notebooks run on Kaggle with two T4 GPUs. They validate the original collection size (774 videos and 440,206 canonical keyframes for the frame-based stages). The [local runner](../run_pipeline.py) also supports other collection sizes.

## Notebook workflow

| Step | Input | Output used by the next stage |
| --- | --- | --- |
| [TransNetV2 shot detection](notebooks/transnetv2_shot_detection.ipynb) | Raw MP4s | Per-video shot checkpoints and `scenes.jsonl`. Check that `status.json` reports completion before continuing. |
| [Local keyframe extraction](video/keyframes.py) | Local video catalog and the completed scenes manifest | `keyframes.jsonl` maps each global frame ID to its original video, frame number and timestamp. |
| [SigLIP2 frame embeddings](notebooks/siglip2_frame_embeddings.ipynb) | Raw MP4s and the canonical manifests | `siglip2.npy` and its metadata. Matrix row `i` represents global frame ID `i`. |
| [YOLO11x object detection](notebooks/yolo11x_object_detection.ipynb) | The same raw MP4s and manifests | `objects_yolo11x.jsonl` with detections grouped by frame and object class. |
| [PaddleOCR and VietOCR text recognition](notebooks/paddleocr_vietocr_text_recognition.ipynb) | Raw MP4s and the matching keyframe manifest | Per-video detection and recognition checkpoints. A complete run produces `ocr_full.jsonl` for the SQLite text index. |

Run TransNetV2 first. Then catalogue the videos on the machine that will decode them, import the shot boundaries and generate the canonical keyframes locally.

```powershell
python run_pipeline.py catalog --video-root "D:/videos"
python run_pipeline.py shots --scenes "D:/notebook-output/scenes.jsonl"
python run_pipeline.py keyframes
```

Attach the resulting `videos.jsonl`, `scenes.jsonl` and `keyframes.jsonl` together with the raw videos on Kaggle. **SigLIP2, YOLO11x and OCR can run independently** once the manifest exists. They decode the selected frames directly from the videos. Copy their final artifacts into the same collection's `data/derived/processed/`. For the full competition OCR output, build its SQLite index before searching.

```powershell
python run_pipeline.py ocr-index
python run_pipeline.py search "a bicycle crossing a bridge"
```

## Local processing

| Command | Stage |
| --- | --- |
| `catalog`, `shots`, `keyframes` | Probe videos, find shot boundaries and select frames within each shot. [Video preprocessing](video/) |
| `siglip2`, `context`, `faiss` | Encode frames, compute optional within-video context vectors or build an optional FAISS index. The search engine can scan the SigLIP2 matrix directly. [Visual embeddings](visual/embeddings.py) |
| `objects`, `captions` | Detect objects with YOLO11x or caption the selected frames with Florence-2. [Object detection](visual/objects.py) · [Caption generation](visual/captions.py) |
| `ocr`, `ocr-index` | Local Paddle detection and VietOCR recognition produce a searchable `ocr.jsonl`. Supply separate environments via `--det-python` and `--rec-python`. The SQLite index builder accepts the full competition notebook output and checks its expected counts. [OCR pipeline](ocr/pipeline.py) · [Index builder](ocr/index.py) |
| `asr`, `import-transcripts` | Transcribe videos with faster-whisper or import timestamped JSONL with `--input`. KIS and QA read the resulting transcript segments. [Speech processing](speech/asr.py) |
| `transcript-index` | Build overlapping transcript windows, a SQLite FTS5 index and optional multilingual E5 vectors (`--embed`). [Transcript index](speech/index.py) |

Run `python -m data_processing.speech.search --root . --query "bicycle"` to search the standalone transcript index. For a collection with precomputed CLIP features, frame maps and object annotations, run `python -m data_processing.structured.prepare --root D:/my-collection`. That workflow writes its frame database, feature matrix and scene manifest under `data/processed/`. [Structured-input preprocessor](structured/prepare.py)

The [path definitions](../source/pipeline/paths.py) resolve artifact names consistently for preprocessing and retrieval. When a collection has an archived `data/v10/` directory and no `data/derived/`, the pipeline uses the archived files in place.
