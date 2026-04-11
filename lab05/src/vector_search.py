import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd
import pymorphy3
from nltk.corpus import stopwords


def ensure_nltk_resources() -> None:
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


ensure_nltk_resources()

morph = pymorphy3.MorphAnalyzer()
russian_stopwords = set(stopwords.words("russian"))

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

IDF_PATH = PROJECT_ROOT / "lab04" / "data" / "idf.csv"
TFIDF_PATH = PROJECT_ROOT / "lab04" / "data" / "tfidf.csv"
INDEX_PATH = PROJECT_ROOT / "lab01" / "data" / "index.txt"

OUTPUT_DIR = PROJECT_ROOT / "lab05" / "data"
OUTPUT_XLSX = OUTPUT_DIR / "search_results.xlsx"


def remove_stress_marks(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = text.replace("\u0301", "")
    text = unicodedata.normalize("NFC", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[А-Яа-яЁё]+", text)


def lemmatize(tokens: list[str]) -> list[str]:
    return [morph.parse(token)[0].normal_form for token in tokens]


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in russian_stopwords]


def preprocess_query(text: str) -> list[str]:
    text = remove_stress_marks(text)
    text = text.lower()
    tokens = tokenize(text)
    tokens = lemmatize(tokens)
    tokens = remove_stopwords(tokens)
    return tokens


def load_idf() -> dict[str, float]:
    idf_df = pd.read_csv(IDF_PATH)
    return dict(zip(idf_df["term"], idf_df["idf"]))


def load_tfidf() -> pd.DataFrame:
    tfidf_df = pd.read_csv(TFIDF_PATH)
    tfidf_df = tfidf_df.set_index("document")
    return tfidf_df


def load_index_urls() -> dict[str, str]:
    url_map = {}
    if not INDEX_PATH.exists():
        return url_map

    with open(INDEX_PATH, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split("\t", maxsplit=1)
            if len(parts) != 2:
                continue
            doc_id, url = parts
            doc_name = f"doc_{int(doc_id):04d}"
            url_map[doc_name] = url

    return url_map


def build_query_vector(query: str, vocabulary: list[str], idf_map: dict[str, float]) -> pd.Series:
    tokens = preprocess_query(query)
    counts = Counter(tokens)
    total_terms = len(tokens)

    query_vector = {}
    for term in vocabulary:
        if total_terms == 0:
            query_vector[term] = 0.0
        else:
            tf = counts[term] / total_terms
            idf = idf_map.get(term, 0.0)
            query_vector[term] = tf * idf

    return pd.Series(query_vector)


def cosine_similarity(vec1: pd.Series, vec2: pd.Series) -> float:
    dot_product = float((vec1 * vec2).sum())
    norm1 = math.sqrt(float((vec1 * vec1).sum()))
    norm2 = math.sqrt(float((vec2 * vec2).sum()))

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def search(query: str, tfidf_df: pd.DataFrame, idf_map: dict[str, float], url_map: dict[str, str], top_k: int = 20) -> pd.DataFrame:
    vocabulary = list(tfidf_df.columns)
    query_vector = build_query_vector(query, vocabulary, idf_map)

    results = []
    for doc_name, row in tfidf_df.iterrows():
        score = cosine_similarity(row, query_vector)
        if score > 0:
            results.append({
                "query": query,
                "document": doc_name,
                "score": round(score, 6),
                "url": url_map.get(doc_name, "")
            })

    results_df = pd.DataFrame(results)
    if results_df.empty:
        return pd.DataFrame(columns=["query", "document", "score", "url"])

    results_df = results_df.sort_values(by="score", ascending=False).head(top_k).reset_index(drop=True)
    return results_df


def save_results(all_results: list[pd.DataFrame]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_excel(writer, sheet_name="all_results", index=False)

        for i, df in enumerate(all_results, start=1):
            sheet_name = f"query_{i}"
            df.to_excel(writer, sheet_name=sheet_name, index=False)


def main() -> None:
    idf_map = load_idf()
    tfidf_df = load_tfidf()
    url_map = load_index_urls()

    queries = [
        "поиск",
        "информация",
        "система",
        "поиск информация",
        "поиск система",
        "информация система",
        "поиск информация система",
    ]

    all_results = []

    for query in queries:
        result_df = search(query, tfidf_df, idf_map, url_map, top_k=20)
        all_results.append(result_df)

        print(f"\nЗапрос: {query}")
        if result_df.empty:
            print("Ничего не найдено")
        else:
            print(result_df[["document", "score"]].to_string(index=False))

    save_results(all_results)

    print("\nГотово.")
    print(f"Результаты сохранены в: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()