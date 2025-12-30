"""
OCR Post-Processor using Local LLM
Fixes OCR errors like fragmented words, duplicates, and reconstruction issues.
"""

import gc
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration
INPUT_FOLDER = Path(__file__).parent / "output"  # OCR output folder
OUTPUT_FOLDER = Path(__file__).parent / "output_fixed"
MODELS_FOLDER = Path(__file__).parent / "models" / "llm"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"  # ~14GB VRAM, fits 16GB GPU

# Alternative models:
# MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"  # ~28GB VRAM, needs 24GB+ GPU
# MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"  # ~16GB VRAM
# MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"  # ~14GB VRAM

SYSTEM_PROMPT = """Du bist ein Experte für die Korrektur von OCR-Fehlern in deutschen Texten.

Deine Aufgabe ist es, den folgenden OCR-Text zu korrigieren:
- Füge fragmentierte Wörter zusammen (z.B. "Kö" + "nig" → "König")
- Entferne doppelte Wortfragmente
- Korrigiere offensichtliche OCR-Fehler
- Rekonstruiere die korrekten Sätze und Absätze
- Behalte die ursprüngliche Bedeutung bei

Gib NUR den korrigierten Text zurück, ohne Erklärungen oder Kommentare."""


def clear_vram():
    """Clear GPU VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("VRAM cleared")


def load_model(model_name: str):
    """Load model and tokenizer, downloading if necessary."""
    print(f"Loading model: {model_name}")
    print(f"Models folder: {MODELS_FOLDER}")
    print("(Will download automatically if not cached)")

    # Ensure models folder exists
    MODELS_FOLDER.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=MODELS_FOLDER,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=MODELS_FOLDER,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    print(f"Model loaded on: {model.device}")
    return model, tokenizer


def fix_ocr_text(model, tokenizer, text: str) -> str:
    """Use LLM to fix OCR errors in text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text}
    ]

    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=len(text) * 2,  # Allow enough space for fixed text
            temperature=0.1,  # Low temperature for consistent output
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()


def process_file(model, tokenizer, input_path: Path, output_path: Path):
    """Process a single OCR text file."""
    with open(input_path, "r", encoding="utf-8") as f:
        ocr_text = f.read()

    if not ocr_text.strip():
        print(f"  -> Skipped (empty)")
        return

    fixed_text = fix_ocr_text(model, tokenizer, ocr_text)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(fixed_text)


def main():
    # Ensure output folder exists
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    # Get list of text files
    txt_files = sorted(INPUT_FOLDER.glob("*.txt"))

    if not txt_files:
        print(f"No text files found in {INPUT_FOLDER}")
        return

    print(f"Found {len(txt_files)} text file(s) to process")

    # Clear VRAM before loading model
    clear_vram()

    # Load model
    model, tokenizer = load_model(MODEL_NAME)

    # Process each file
    for i, input_path in enumerate(txt_files, 1):
        print(f"[{i}/{len(txt_files)}] Processing: {input_path.name}")

        output_path = OUTPUT_FOLDER / input_path.name

        try:
            process_file(model, tokenizer, input_path, output_path)
            print(f"  -> Saved: {output_path.name}")
        except Exception as e:
            print(f"  -> Error: {e}")

    # Clear VRAM after processing
    del model
    del tokenizer
    clear_vram()

    print(f"\nDone! Fixed results saved to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
