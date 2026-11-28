# AIC 2026 · Multimodal Video Retrieval

I built this pipeline to find moments in a video collection from natural-language queries. It supports known-item search (KIS), chronological alignment of multiple events (TRAKE), and visual question answering (QA). Every indexed frame has a video ID, a frame position and a timestamp, so retrieval can return to the original footage.

## Build a collection

Use Python 3.11. Run the commands from this repository. The [original environment snapshot](requirements.txt) includes CUDA-specific PyTorch pins. The visual pipeline uses PyTorch, Transformers with SigLIP support, Pillow, OpenCV and NumPy. Local shot detection uses a TransNetV2 inference checkout with weights, its runtime and FFmpeg.

```powershell
python run_pipeline.py build --video-root "D:/videos" --transnet-repo "D:/models/TransNetV2"
```

The build creates a video catalog, detects shots, extracts keyframes and encodes them with SigLIP2. Each row in the embedding matrix corresponds to the same global frame ID in the keyframe manifest. Add `--with-objects`, `--with-ocr` or `--with-asr` to generate those channels locally. The [processing guide](data_processing/README.md) maps the four competition notebooks to their inputs and outputs.

To reuse completed notebook shot boundaries, pass `--scenes path/to/scenes.jsonl` in place of `--transnet-repo`. To search a collection with an existing index, go straight to the retrieval commands below. Set the collection root **before** the command, for example `python run_pipeline.py --root "D:/my-collection" search "a cyclist on a bridge"`. New collections use `data/derived/processed/`. The path resolver also recognizes archived competition layouts.

## Search the footage

| Task | How it finds the evidence | Implementation |
| --- | --- | --- |
| KIS | Rank candidate frames by visual similarity, then refine the ranking with available text, speech and object evidence. | [Candidate retrieval](source/pipeline/search/index.py) · [Frame refinement](source/pipeline/search/kis_refine.py) |
| TRAKE | Retrieve candidates for each event, then align them in order within a single video using dynamic programming. | [Temporal alignment](source/pipeline/search/temporal.py) · [Boundary refinement](source/pipeline/search/trake_refine.py) |
| QA | Shortlist scenes, inspect nearby frames and use visual or textual evidence to answer the question. | [QA engine](source/pipeline/search/qa.py) · [Frame decoding](data_processing/video/frames.py) |

```powershell
python run_pipeline.py search "a cyclist crosses a bridge" --top-k 10
python run_pipeline.py temporal "a cyclist approaches || the cyclist crosses the bridge"
python run_pipeline.py qa "What color is the bicycle?"
```

For a competition query directory, `batch` runs event-aware KIS, QA scouting and TRAKE refinement. It recognizes names such as `01-kis.txt`, `02-qa.txt` and `03-trake.txt`. The command writes CSV files and validates a local submission ZIP. Provider-backed stages such as Gemini QA require the corresponding model access and local credentials. See the [batch runner](source/pipeline/batch.py) and [submission formats](source/pipeline/submission.py).

The default TRAKE refinement uses a vision-language model to select finer frame boundaries. Pass `--no-trake-localize` to submit the frame positions from temporal alignment directly.

```powershell
python run_pipeline.py batch path/to/queries --output-dir outputs
python run_pipeline.py --help
python -m pytest -q
```
