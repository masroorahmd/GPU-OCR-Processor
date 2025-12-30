"""Merge all text files from output_fixed into a single composition file."""

from pathlib import Path


# Configuration
INPUT_DIR = Path("output_fixed")
OUTPUT_DIR = Path("output_final")
OUTPUT_FILE = OUTPUT_DIR / "composition.txt"


def merge_texts(input_dir: Path, output_file: Path) -> int:
    """Concatenate all .txt files from input_dir into output_file.

    Args:
        input_dir: Directory containing .txt files to merge
        output_file: Path to the output composition file

    Returns:
        Number of files merged
    """
    txt_files = sorted(input_dir.glob("*.txt"))

    if not txt_files:
        print(f"No .txt files found in {input_dir}")
        return 0

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as out:
        for txt_file in txt_files:
            content = txt_file.read_text(encoding="utf-8")
            out.write(content)

    return len(txt_files)


def main() -> None:
    print(f"Merging text files from {INPUT_DIR}...")
    count = merge_texts(INPUT_DIR, OUTPUT_FILE)
    if count > 0:
        print(f"Merged {count} files into {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
