# GPU OCR Processor

A GPU-accelerated OCR pipeline for German documents using PaddleOCR, with optional LLM-based post-processing to fix OCR errors.

## Features

- **GPU-accelerated OCR** using PaddleOCR with German language support
- **Batch processing** of images from input folder
- **LLM post-processing** to fix fragmented words, duplicates, and reconstruction errors
- **Local model caching** for offline usage after initial download

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA support
- ~14GB VRAM for LLM post-processing (Qwen2.5-7B)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/mahmadhuebsch/GPU-OCR-Processor.git
cd GPU-OCR-Processor
```

2. Create a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/macOS
```

3. Install dependencies:
```bash
pip install -r requirements.txt -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
```

## Usage

### Step 1: OCR Processing

Place your images in the `input/` folder and run:

```bash
python ocr_processor.py
```

**Supported formats:** JPG, JPEG, PNG, BMP, TIFF, TIF, WEBP

Results are saved as text files in the `output/` folder.

### Step 2: LLM Post-Processing (Optional)

To fix OCR errors using a local LLM:

```bash
python ocr_postprocess.py
```

This reads text files from `output/` and saves corrected versions to `output_fixed/`.

## Project Structure

```
GPU-OCR-Processor/
├── input/           # Place images here
├── output/          # OCR results (text files)
├── output_fixed/    # LLM-corrected results
├── models/
│   ├── ocr/         # PaddleOCR models (auto-downloaded)
│   └── llm/         # LLM models (auto-downloaded)
├── ocr_processor.py
├── ocr_postprocess.py
└── requirements.txt
```

## Configuration

### OCR Processor (`ocr_processor.py`)

- Language: German (configurable via `lang` parameter)
- GPU acceleration enabled by default

### LLM Post-Processor (`ocr_postprocess.py`)

Default model: `Qwen/Qwen2.5-7B-Instruct` (~14GB VRAM)

Alternative models (edit `MODEL_NAME` in the script):
- `Qwen/Qwen2.5-14B-Instruct` - Higher quality, needs 24GB+ VRAM
- `meta-llama/Llama-3.1-8B-Instruct` - ~16GB VRAM
- `mistralai/Mistral-7B-Instruct-v0.3` - ~14GB VRAM

## License

This project is licensed under the [MIT License](LICENSE).
