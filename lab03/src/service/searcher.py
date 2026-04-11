from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

INDEX_PATH = PROJECT_ROOT / "lab03" / "data" / "index.txt"


def load_index():
    index = {}

    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        for line in f:
            term, docs = line.strip().split(": ")
            doc_ids = set(map(int, docs.split(", ")))
            index[term] = doc_ids

    return index


def get_all_docs(index):
    all_docs = set()
    for docs in index.values():
        all_docs |= docs
    return all_docs


def normalize_query(query: str) -> str:
    query = query.replace(" ИЛИ ", " | ")
    query = query.replace(" И ", " & ")
    query = query.replace(" НЕ ", " !")
    return query.strip()


def boolean_search(index, query):
    all_docs = get_all_docs(index)
    query = normalize_query(query)
    tokens = query.split()

    result = None
    operator = None

    for token in tokens:
        if token in {"&", "|"}:
            operator = token
            continue

        if token.startswith("!"):
            word = token[1:]
            docs = all_docs - index.get(word, set())
        else:
            docs = index.get(token, set())

        if result is None:
            result = docs
        else:
            if operator == "&":
                result &= docs
            elif operator == "|":
                result |= docs

    return result if result is not None else set()


if __name__ == "__main__":
    index = load_index()

    print("Введите запрос (пример: поиск & информация):")
    query = input("> ")

    result = boolean_search(index, query)

    print("Результат:", sorted(result))