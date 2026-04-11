from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

INPUT_DIR = PROJECT_ROOT / "lab02" / "data" / "docs"
OUTPUT_INDEX = PROJECT_ROOT / "lab03" / "data" / "index.txt"


def build_index():
    index = defaultdict(set)

    files = sorted(INPUT_DIR.glob("*.txt"))

    for file_path in files:
        doc_id = int(file_path.stem.split("_")[1])

        with open(file_path, "r", encoding="utf-8") as f:
            words = f.read().split()

        for word in words:
            index[word].add(doc_id)

    return index


def save_index(index):
    OUTPUT_INDEX.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_INDEX, "w", encoding="utf-8") as f:
        for term in sorted(index.keys()):
            docs = sorted(index[term])
            docs_str = ", ".join(map(str, docs))
            f.write(f"{term}: {docs_str}\n")


if __name__ == "__main__":
    index = build_index()
    save_index(index)

    print("Индекс построен!")