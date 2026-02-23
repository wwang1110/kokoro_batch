# CLAUDE.md

## Project Overview

Kokoro Batch Inference is a batch-optimized text-to-speech (TTS) system based on [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). It converts multiple text inputs to speech simultaneously using PyTorch with GPU acceleration.

**Key capabilities:** batch TTS processing, 32+ voice profiles (American/British English, Spanish), variable speech speed, CUDA acceleration with optional FP16 mixed precision, integrated grapheme-to-phoneme (G2P) conversion.

## Repository Structure

```
kokoro_batch/
├── pipeline.py              # Main TTS pipeline (model init, G2P, batch synthesis)
├── demo.py                  # End-to-end demonstration with 30 test cases
├── kokoro/                  # Core neural network model
│   ├── __init__.py
│   ├── model.py             # KModel - main TTS model (PLBERT + prosody + decoder)
│   ├── istftnet.py          # Decoder & inverse STFT audio generation
│   └── modules.py           # Neural network building blocks
├── tts_components/          # Pipeline support modules
│   ├── __init__.py
│   ├── config.py            # Environment-based configuration (Config class)
│   ├── integrated_g2p.py    # Grapheme-to-phoneme conversion via misaki
│   └── utils.py             # Text splitting & batching utilities
├── pyproject.toml           # Project metadata, dependencies, tool configs
├── requirements.txt         # Minimal pip dependency list
└── .gitignore               # Excludes *.wav, *.onnx, cache/, demo/, __pycache__/
```

## Architecture

The processing pipeline flows as:

1. **Text splitting** (`tts_components/utils.py`) - Split long text into chunks respecting sentence boundaries
2. **G2P conversion** (`tts_components/integrated_g2p.py`) - Convert text chunks to phonemes via misaki library
3. **Parameter preparation** (`pipeline.py`) - Convert phonemes to token IDs, pad sequences, load voice vectors
4. **Model inference** (`kokoro/model.py`) - PLBERT linguistic features -> prosody prediction -> mel-spectrogram generation
5. **Audio synthesis** (`kokoro/istftnet.py`) - Mel-spectrogram to waveform via learned inverse STFT

Key classes:
- `KPipeline` (`pipeline.py`) - Orchestrates the full pipeline; entry point for inference
- `KModel` (`kokoro/model.py`) - PyTorch model wrapping PLBERT, prosody predictor, text encoder, and decoder
- `IntegratedG2P` (`tts_components/integrated_g2p.py`) - Batch G2P using misaki (supports en-us, en-gb, es)
- `Config` (`tts_components/config.py`) - Runtime config from environment variables

## Setup & Development

**Python version:** 3.12+ required (supports 3.13)

**Environment setup:**
```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

**Run the demo:**
```bash
python demo.py
```

The demo processes 30 text samples across 10 voices and writes WAV files (24kHz) to `demo/`.

**Environment variables:**
| Variable | Default | Description |
|---|---|---|
| `KOKORO_FP16` | `false` | Enable FP16 mixed precision |
| `KOKORO_MAX_BATCH_SIZE` | `16` | Max items per inference batch |
| `KOKORO_MAX_CHARS_PER_CHUNK` | `200` | Max characters per text chunk |

## Dependencies

Core runtime dependencies (see `pyproject.toml`):
- `torch>=2.1.0` (CUDA 12.8 index configured for `uv`)
- `numpy>=1.21.0`, `soundfile` - audio processing
- `misaki[en]==0.9.4` - G2P conversion
- `spacy==3.8.7` + `en_core_web_sm` model - NLP
- `transformers`, `huggingface_hub` - model loading
- `pydantic` - data validation

Dev dependencies: `pytest`, `pytest-asyncio`, `black`, `flake8`, `mypy`

## Testing

**Framework:** pytest with pytest-asyncio

**Config** (in `pyproject.toml`):
- Test directory: `tests/`
- File patterns: `test_*.py`, `*_test.py`
- Async mode: auto
- Default flags: `-v --tb=short`

**Run tests:**
```bash
pytest
```

Note: The `tests/` directory does not currently contain test files. Validation is done through `demo.py`.

## Code Quality

- **Formatter:** Black (line length 88)
- **Linter:** Flake8
- **Type checker:** MyPy (Python 3.12, `ignore_missing_imports = true`, `disallow_untyped_defs = false`)

```bash
black .
flake8 .
mypy .
```

## Key Conventions

- **Model files** are downloaded from HuggingFace Hub at runtime and cached locally in `cache/`
- **Voice profiles** follow the naming convention `{accent}{gender}_{name}` (e.g., `af_heart` = American female "heart", `bm_daniel` = British male "daniel")
- **Max input sequence length** is 510 tokens (enforced in `pipeline.py:145`)
- **Audio output** is 24kHz sample rate WAV
- **Logging** uses Python's standard `logging` module throughout
- **No HTTP/API server** in this repo - it is a library for batch inference
- Generated files (`.wav`, `.onnx`, `cache/`, `demo/`) are gitignored and should not be committed

## Voice Profiles (32 total)

| Prefix | Accent | Gender | Voices |
|---|---|---|---|
| `af_` | American | Female | alloy, aoede, bella, heart, jessica, kore, nicole, nova, river, sarah, sky |
| `am_` | American | Male | adam, echo, eric, fenrir, liam, michael, onyx, puck, santa |
| `bf_` | British | Female | alice, emma, isabella, lily |
| `bm_` | British | Male | daniel, fable, george, lewis |
| `ef_` | European | Female | dora |
| `em_` | European | Male | alex, santa |
