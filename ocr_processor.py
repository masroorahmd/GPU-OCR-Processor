"""
PaddleOCR Image Processor
Processes images from input folder and saves OCR results as text files to output folder.
"""

import os
from pathlib import Path

# Configuration
INPUT_FOLDER = Path(__file__).parent / "input"
OUTPUT_FOLDER = Path(__file__).parent / "output"
MODELS_FOLDER = Path(__file__).parent / "models" / "ocr"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# Set PaddleX models directory before importing paddleocr
MODELS_FOLDER.mkdir(parents=True, exist_ok=True)
os.environ["PADDLE_PDX_CACHE_HOME"] = str(MODELS_FOLDER)

from paddleocr import PaddleOCR


def init_ocr():
    """Initialize PaddleOCR with German language support and GPU acceleration."""
    return PaddleOCR(
        use_textline_orientation=True,
        lang="german",
        device="gpu"
    )


def process_image(ocr, image_path: Path) -> str:
    """Process a single image and return extracted text."""
    result = ocr.predict(str(image_path))

    if not result or not result[0]:
        return ""

    # PaddleOCR 3.x returns OCRResult objects with rec_texts attribute
    texts = result[0].get("rec_texts", [])
    return "\n".join(texts)


def save_result(text: str, output_path: Path):
    """Save OCR result to a text file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    # Ensure folders exist
    INPUT_FOLDER.mkdir(exist_ok=True)
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    # Get list of images
    images = [
        f for f in INPUT_FOLDER.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not images:
        print(f"No images found in {INPUT_FOLDER}")
        print(f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
        return

    print(f"Found {len(images)} image(s) to process")
    print("Initializing PaddleOCR (German)...")

    ocr = init_ocr()

    for i, image_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] Processing: {image_path.name}")

        try:
            text = process_image(ocr, image_path)
            output_path = OUTPUT_FOLDER / f"{image_path.stem}.txt"
            save_result(text, output_path)
            print(f"  -> Saved: {output_path.name}")
        except Exception as e:
            print(f"  -> Error: {e}")

    print(f"\nDone! Results saved to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
