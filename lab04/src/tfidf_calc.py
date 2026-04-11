import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

INPUT_DIR = PROJECT_ROOT / "lab02" / "data" / "docs"
OUTPUT_DIR = PROJECT_ROOT / "lab04" / "data"

TF_PATH = OUTPUT_DIR / "tf.csv"
IDF_PATH = OUTPUT_DIR / "idf.csv"
TFIDF_PATH = OUTPUT_DIR / "tfidf.csv"


def load_documents(input_dir: Path) -> dict[str, list[str]]:
    """
    Загружает документы из папки:
    {
        "doc_0001": ["слово1", "слово2", ...],
        ...
    }
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Папка с обработанными документами не найдена: {input_dir}")

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"В папке нет .txt файлов: {input_dir}")

    documents = {}
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as file:
            documents[file_path.stem] = file.read().split()

    return documents


def prepare_statistics(documents: dict[str, list[str]]):
    """
    Готовит статистику для ускорения вычислений:
    - vocabulary: список всех терминов
    - term_counts: частоты терминов по документам
    - doc_lengths: длины документов
    - doc_freq: document frequency для каждого термина
    """
    term_counts = {}
    doc_lengths = {}
    doc_freq = defaultdict(int)
    vocabulary = set()

    for doc_name, tokens in documents.items():
        counts = Counter(tokens)
        unique_terms = set(tokens)

        term_counts[doc_name] = counts
        doc_lengths[doc_name] = len(tokens)

        for term in unique_terms:
            doc_freq[term] += 1

        vocabulary.update(unique_terms)

    vocabulary = sorted(vocabulary)
    return vocabulary, term_counts, doc_lengths, doc_freq


def compute_tf(
    documents: dict[str, list[str]],
    vocabulary: list[str],
    term_counts: dict[str, Counter],
    doc_lengths: dict[str, int],
) -> pd.DataFrame:
    """
    TF = count(term in doc) / total_terms_in_doc
    """
    tf_data = {}

    for doc_name in sorted(documents.keys()):
        counts = term_counts[doc_name]
        total_terms = doc_lengths[doc_name]

        tf_data[doc_name] = {
            term: round(counts[term] / total_terms, 6) if total_terms > 0 else 0.0
            for term in vocabulary
        }

    tf_df = pd.DataFrame.from_dict(tf_data, orient="index")
    tf_df.index.name = "document"
    return tf_df


def compute_idf(vocabulary: list[str], doc_freq: dict[str, int], total_docs: int) -> pd.DataFrame:
    """
    IDF = ln(N / df)
    """
    rows = []

    for term in vocabulary:
        df = doc_freq[term]
        idf_value = math.log(total_docs / df) if df > 0 else 0.0
        rows.append({
            "term": term,
            "df": df,
            "idf": round(idf_value, 6),
        })

    idf_df = pd.DataFrame(rows).sort_values("term").reset_index(drop=True)
    return idf_df


def compute_tfidf(tf_df: pd.DataFrame, idf_df: pd.DataFrame) -> pd.DataFrame:
    """
    TF-IDF = TF * IDF
    """
    idf_series = idf_df.set_index("term")["idf"]
    tfidf_df = tf_df.mul(idf_series, axis=1).round(6)
    tfidf_df.index.name = "document"
    return tfidf_df


def save_tables(tf_df: pd.DataFrame, idf_df: pd.DataFrame, tfidf_df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    tf_df.to_csv(TF_PATH, encoding="utf-8-sig")
    idf_df.to_csv(IDF_PATH, index=False, encoding="utf-8-sig")
    tfidf_df.to_csv(TFIDF_PATH, encoding="utf-8-sig")


def main() -> None:
    documents = load_documents(INPUT_DIR)
    print(f"Найдено документов: {len(documents)}")

    vocabulary, term_counts, doc_lengths, doc_freq = prepare_statistics(documents)
    print(f"Уникальных терминов: {len(vocabulary)}")

    tf_df = compute_tf(documents, vocabulary, term_counts, doc_lengths)
    print("TF посчитан")

    idf_df = compute_idf(vocabulary, doc_freq, len(documents))
    print("IDF посчитан")

    tfidf_df = compute_tfidf(tf_df, idf_df)
    print("TF-IDF посчитан")

    save_tables(tf_df, idf_df, tfidf_df, OUTPUT_DIR)

    print("Готово.")
    print(f"TF сохранён в: {TF_PATH}")
    print(f"IDF сохранён в: {IDF_PATH}")
    print(f"TF-IDF сохранён в: {TFIDF_PATH}")


if __name__ == "__main__":
    main()