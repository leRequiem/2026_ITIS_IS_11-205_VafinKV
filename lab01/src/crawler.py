import os
import re
import time
import argparse
from collections import deque
from urllib.parse import urljoin, urlparse, unquote

import requests
import trafilatura
from bs4 import BeautifulSoup
from langdetect import detect, LangDetectException


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0 Safari/537.36"
    )
}


def normalize_url(url: str) -> str:
    """
    Приводит URL к каноническому виду:
    - убирает fragment (#...)
    - декодирует путь (%D0... -> кириллица)
    - убирает завершающий слэш
    - отбрасывает query-параметры
    """
    parsed = urlparse(url)

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = unquote(parsed.path)

    if path.endswith("/") and path != "/":
        path = path[:-1]

    return f"{scheme}://{netloc}{path}"


def get_document_key(url: str) -> str:
    """
    Возвращает ключ документа для удаления дублей.
    """
    parsed = urlparse(normalize_url(url))
    return f"{parsed.netloc.lower()}{parsed.path}"


def is_http_url(url: str) -> bool:
    return urlparse(url).scheme in {"http", "https"}


def get_domain(url: str) -> str:
    return urlparse(url).netloc.lower()


def is_same_domain(seed_domain: str, url: str) -> bool:
    return get_domain(url) == seed_domain


def is_article_url(url: str) -> bool:
    """
    Пропускаем только обычные статьи Википедии.
    """
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    path = unquote(parsed.path)

    if "/w/index.php" in url:
        return False

    if "wikipedia.org" not in domain:
        return True

    banned_exact = {
        "/wiki/Заглавная_страница",
    }

    banned_prefixes = [
        "/wiki/Википедия:",
        "/wiki/Служебная:",
        "/wiki/Справка:",
        "/wiki/Портал:",
        "/wiki/Категория:",
        "/wiki/Шаблон:",
        "/wiki/Файл:",
        "/wiki/MediaWiki:",
        "/wiki/Обсуждение:",
        "/wiki/Участник:",
        "/wiki/Проект:",
        "/wiki/Special:",
    ]

    if path in banned_exact:
        return False

    return not any(path.startswith(prefix) for prefix in banned_prefixes)


def count_words(text: str) -> int:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text)
    return len(words)


def is_russian_text(text: str) -> bool:
    if not text or len(text) < 200:
        return False

    try:
        if detect(text) == "ru":
            return True
    except LangDetectException:
        pass

    cyrillic_chars = re.findall(r"[А-Яа-яЁё]", text)
    ratio = len(cyrillic_chars) / max(len(text), 1)
    return ratio > 0.25


def fetch_page(url: str, timeout: int = 15) -> str | None:
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type:
            return None

        response.encoding = response.apparent_encoding
        return response.text
    except requests.RequestException:
        return None


def extract_text_from_html(html: str, url: str) -> str:
    extracted = trafilatura.extract(
        html,
        url=url,
        include_links=False,
        include_images=False,
        include_tables=False,
        favor_precision=True,
    )
    if extracted:
        return extracted.strip()

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def extract_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        full_url = normalize_url(urljoin(base_url, href))

        if is_http_url(full_url):
            links.append(full_url)

    return links


def save_document(output_dir: str, doc_id: int, text: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    filename = f"doc_{doc_id:04d}.txt"
    path = os.path.join(output_dir, filename)

    with open(path, "w", encoding="utf-8") as file:
        file.write(text)

    return path


def append_to_index(index_path: str, doc_id: int, url: str) -> None:
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    with open(index_path, "a", encoding="utf-8") as file:
        file.write(f"{doc_id}\t{url}\n")


def process_single_seed(
    seed_url: str,
    output_docs_dir: str,
    index_path: str,
    max_docs: int,
    min_words: int,
    delay: float,
    visited_global: set[str],
    saved_urls: set[str],
    start_doc_id: int,
) -> int:
    """
    Обходит один стартовый URL и его дочерние страницы.
    Возвращает следующий свободный номер документа.
    """
    seed_url = normalize_url(seed_url)
    seed_domain = get_domain(seed_url)

    queue_urls = deque([seed_url])
    visited_local = set()

    doc_id = start_doc_id

    while queue_urls and doc_id <= max_docs:
        current_url = normalize_url(queue_urls.popleft())

        if current_url in visited_local or current_url in visited_global:
            continue

        visited_local.add(current_url)
        visited_global.add(current_url)

        if not is_same_domain(seed_domain, current_url):
            continue

        if not is_article_url(current_url):
            continue

        print(f"[{doc_id - 1}/{max_docs}] Обрабатываю: {current_url}")

        html = fetch_page(current_url)
        if not html:
            continue

        child_links = extract_links(html, current_url)
        for link in child_links:
            link = normalize_url(link)
            if (
                link not in visited_local
                and link not in visited_global
                and is_same_domain(seed_domain, link)
                and is_article_url(link)
            ):
                queue_urls.append(link)

        text = extract_text_from_html(html, current_url)
        if not text:
            continue

        text = re.sub(r"\s+", " ", text).strip()

        if not is_russian_text(text):
            continue

        words_count = count_words(text)
        if words_count < min_words:
            continue

        document_key = get_document_key(current_url)
        if document_key in saved_urls:
            continue

        save_document(output_docs_dir, doc_id, text)
        append_to_index(index_path, doc_id, current_url)
        saved_urls.add(document_key)

        print(f"Сохранён doc_{doc_id:04d}.txt | слов: {words_count}")
        doc_id += 1
        time.sleep(delay)

    return doc_id


def crawl(
    start_urls: list[str],
    output_docs_dir: str,
    index_path: str,
    max_docs: int = 100,
    min_words: int = 1000,
    delay: float = 1.0,
) -> None:
    """
    Обрабатываем стартовые URL по очереди.
    """
    normalized_urls = [normalize_url(url) for url in start_urls if is_http_url(url)]

    visited_global = set()
    saved_urls = set()
    doc_id = 1

    if os.path.exists(index_path):
        os.remove(index_path)

    for seed_url in normalized_urls:
        if doc_id > max_docs:
            break

        print(f"\n=== Стартовый URL: {seed_url} ===")
        doc_id = process_single_seed(
            seed_url=seed_url,
            output_docs_dir=output_docs_dir,
            index_path=index_path,
            max_docs=max_docs,
            min_words=min_words,
            delay=delay,
            visited_global=visited_global,
            saved_urls=saved_urls,
            start_doc_id=doc_id,
        )

    print("\nГотово.")
    print(f"Сохранено документов: {doc_id - 1}")
    print(f"Файл индекса: {index_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Краулер для задания №1 по информационному поиску"
    )

    parser.add_argument(
        "urls",
        nargs="+",
        help="Стартовые URL-адреса (можно передать несколько)"
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=100,
        help="Максимальное число документов для скачивания"
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=1000,
        help="Минимальное число слов в документе"
    )
    parser.add_argument(
        "--output-dir",
        default="data/docs",
        help="Папка для сохранения документов"
    )
    parser.add_argument(
        "--index-path",
        default="data/index.txt",
        help="Путь к index.txt"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Задержка между запросами в секундах"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    crawl(
        start_urls=args.urls,
        output_docs_dir=args.output_dir,
        index_path=args.index_path,
        max_docs=args.max_docs,
        min_words=args.min_words,
        delay=args.delay,
    )