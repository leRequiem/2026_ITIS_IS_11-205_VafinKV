import re
import unicodedata
from pathlib import Path

import nltk
from nltk.corpus import stopwords
import pymorphy3


def ensure_nltk_resources() -> None:
    """
    Скачивает stopwords для NLTK, если они ещё не установлены.
    """
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


ensure_nltk_resources()

morph = pymorphy3.MorphAnalyzer()
russian_stopwords = set(stopwords.words("russian"))

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent

INPUT_DIR = PROJECT_ROOT / "lab01" / "data" / "docs"
OUTPUT_DIR = PROJECT_ROOT / "lab02" / "data" / "docs"


def remove_stress_marks(text: str) -> str:
    """
    Удаляет только знак ударения, не ломая букву 'й'.
    """
    text = unicodedata.normalize("NFD", text)

    # удаляем только combining acute accent
    text = text.replace("\u0301", "")

    text = unicodedata.normalize("NFC", text)
    return text


def tokenize(text: str) -> list[str]:
    """
    Разбивает текст на токены.
    Оставляем только русские слова.
    """
    return re.findall(r"[А-Яа-яЁё]+", text)


def lemmatize(tokens: list[str]) -> list[str]:
    """
    Приводит токены к нормальной форме.
    """
    lemmas = []
    for token in tokens:
        lemma = morph.parse(token)[0].normal_form
        lemmas.append(lemma)
    return lemmas


def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Удаляет русские стоп-слова.
    """
    return [token for token in tokens if token not in russian_stopwords]


def process_text(text: str) -> str:
    """
    Полный конвейер обработки текста:
    1. удаление знаков ударения
    2. приведение к нижнему регистру
    3. токенизация
    4. лемматизация
    5. удаление стоп-слов
    """
    text = remove_stress_marks(text)
    text = text.lower()
    tokens = tokenize(text)
    lemmas = lemmatize(tokens)
    filtered_tokens = remove_stopwords(lemmas)
    return " ".join(filtered_tokens)


def process_all_docs(input_dir: Path, output_dir: Path) -> None:
    """
    Обрабатывает все .txt документы из input_dir
    и сохраняет результат в output_dir.
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Папка с исходными документами не найдена: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"В папке нет .txt файлов: {input_dir}")

    print(f"Исходная папка: {input_dir}")
    print(f"Папка результата: {output_dir}")
    print(f"Найдено документов: {len(files)}\n")

    for file_path in files:
        print(f"Обрабатываю: {file_path.name}")

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        processed_text = process_text(text)

        output_path = output_dir / file_path.name
        with open(output_path, "w", encoding="utf-8") as file:
            file.write(processed_text)

    print("\nГотово.")
    print(f"Обработанные документы сохранены в: {output_dir}")


if __name__ == "__main__":
    process_all_docs(INPUT_DIR, OUTPUT_DIR)