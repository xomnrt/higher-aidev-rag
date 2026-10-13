"""Шаблон для реализации RAG по справке Яндекс Метрики."""

from __future__ import annotations

import os
from pathlib import Path
import re
from openai import OpenAI
from rank_bm25 import BM25Okapi
from typing import TypedDict

# бонус за совпадение
META_BONUS_PER_MATCH = 2
TOP_LIMIT = 3

# Цена в курсе: 0,1 ₽ за 1000 токенов (вход + выход).
PRICE_PER_1K_RUB = 0.1

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path('metrica-docs-snapshot/docs')

# Служебные слова для очистки запроса перед BM25.
QUERY_STOPWORDS = frozenset(
    {
        'и',
        'в',
        'на',
        'по',
        'для',
        'а',
        'с',
        'к',
        'из',
        'не',
        'у',
        'или',
        'это',
        'что',
        'как',
        'где',
        'такое',
    }
)

# Тестовые вопросы
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]
class Chunk(TypedDict):
    path: str
    title: str
    text: str

ScoredChunk = tuple[float, Chunk]

class SearchIndex(TypedDict):
    chunks: list[Chunk]
    bm25: BM25Okapi

class Answer(TypedDict):
    answer: str                 # текст ответа модели
    sources: list[str]          # пути файлов (сортировка по релевантности, до 3 шт)
    cost_rub: float             # стоимость

def _calculate_cost(prompt_tokens: int, completion_tokens: int, price_per_rub: float) -> float:
    return round((prompt_tokens + completion_tokens) / 1000 * price_per_rub, 4)

def _extract_title(text: str) -> str:
    normalised_text = text.split('\n')
    for line in normalised_text:
        if line.strip().startswith("#"):
            return line;
    return ""

def _recursive_markdown_splitter(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError('chunk_size должен быть больше нуля')

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            'chunk_overlap должен быть от 0 до chunk_size'
        )

    separators: list[re.Pattern[str]] = [
        re.compile(r'(?=^#{1,6}\s)', re.MULTILINE),
        re.compile(r'(?=\n\n)'),
        re.compile(r'(?=\n)'),
        re.compile(r'(?= )'),
    ]
    code_block_pattern = re.compile(
        r'^(`{3,}|~{3,})[^\n]*\n.*?^\1[ \t]*(?:\n|$)',
        re.MULTILINE | re.DOTALL,
    )

    def _split(
        text_to_split: str,
        separator_index: int,
    ) -> list[str]:
        if len(text_to_split) <= chunk_size:
            return [text_to_split]

        if separator_index == len(separators):
            step = chunk_size - chunk_overlap
            return [
                text_to_split[start:start + step]
                for start in range(0, len(text_to_split), step)
            ]

        parts = separators[separator_index].split(text_to_split)
        parts = [part for part in parts if part]

        if len(parts) == 1:
            return _split(text_to_split, separator_index + 1)

        split_parts: list[str] = []

        for part in parts:
            if len(part) <= chunk_size:
                split_parts.append(part)
            else:
                split_parts.extend(
                    _split(part, separator_index + 1)
                )

        return split_parts

    def _split_preserving_code_blocks(text_to_split: str) -> list[str]:
        parts: list[str] = []
        start = 0

        for match in code_block_pattern.finditer(text_to_split):
            parts.extend(_split(text_to_split[start:match.start()], 0))

            code_block = match.group()
            if len(code_block) <= chunk_size:
                parts.append(code_block)
            else:
                parts.extend(_split(code_block, 2))

            start = match.end()

        parts.extend(_split(text_to_split[start:], 0))
        return [part for part in parts if part]

    def _get_overlap(chunk: str, max_length: int) -> str:
        if max_length <= 0:
            return ''

        overlap_start = len(chunk) - max_length

        for match in code_block_pattern.finditer(chunk):
            if match.start() < overlap_start < match.end():
                if len(chunk) - match.start() <= max_length:
                    overlap_start = match.start()
                else:
                    overlap_start = match.end()
                break

        overlap = chunk[overlap_start:]

        if code_block_pattern.match(overlap):
            return overlap

        for separator in ('\n\n', '\n', ' '):
            _, found, overlap_after_separator = overlap.partition(separator)
            if found and overlap_after_separator.strip():
                return overlap_after_separator

        return ''

    parts = _split_preserving_code_blocks(text)
    chunks: list[str] = []
    current_chunk = ''

    for part in parts:
        if not part:
            continue

        if len(current_chunk) + len(part) <= chunk_size:
            current_chunk += part
            continue

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        available_for_overlap = chunk_size - len(part)
        actual_overlap = min(
            chunk_overlap,
            available_for_overlap,
            len(current_chunk),
        )
        overlap_text = _get_overlap(current_chunk, actual_overlap)
        current_chunk = overlap_text + part

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def _split_into_chunks(text: str, max_symbols: int) -> list[str]:
    overlap = int(max_symbols * 0.1)
    return _recursive_markdown_splitter(text, chunk_size=max_symbols, chunk_overlap=overlap)

def _load_documents(dir_path: Path) -> list[Chunk]:

    if not dir_path.exists():
        raise FileNotFoundError(
            f'Документы по пути {dir_path} не найдены'
        )

    docs: list[Chunk] = []
    for file_path in dir_path.rglob('*.md'):
        relative_path = file_path.relative_to(dir_path).as_posix()

        text = file_path.read_text(encoding='utf-8')
        title = _extract_title(text)
        chunks = _split_into_chunks(text, 4000)

        for chunk in chunks:
            docs.append({
                'path': relative_path,
                'title': title,
                'text': chunk,
            })

    return docs

def _normalize_and_tokenize(text: str, stopwords: frozenset[str]) -> list[str]:
    normalized_text = text.lower().replace('ё', 'е')
    tokens_from_text = re.findall(r'[A-Za-zА-Яа-я0-9_]+', normalized_text)
    tokens_from_text_cleaned = [
        token
        for token in tokens_from_text
        if token not in stopwords
    ]

    if not tokens_from_text_cleaned:
        return tokens_from_text

    return tokens_from_text_cleaned

def _build_index(dir_path: Path) -> SearchIndex:
    docs = _load_documents(dir_path)

    if not docs:
        raise ValueError(
            f'В каталоге {dir_path} нет Markdown-документов'
        )

    tokenized_documents = [
        _normalize_and_tokenize(
            f"{item['path']} {item['title']} {item['text']}",
            frozenset(),
        )
        for item in docs
    ]

    bm25 = BM25Okapi(tokenized_documents)

    return {
        'chunks': docs,
        'bm25': bm25,
    }

INDEX: SearchIndex = _build_index(DEFAULT_DOCS_DIR)

def _get_scored_chunks(
    question: str,
    index: SearchIndex,
    stopwords: frozenset[str],
) -> list[ScoredChunk]:
    query_tokens = _normalize_and_tokenize(question, stopwords)
    scores = index['bm25'].get_scores(query_tokens)
    chunks = index['chunks']

    scored_chunks: list[ScoredChunk] = []

    for chunk, bm25_score in zip(chunks, scores):
        metadata_tokens = set(_normalize_and_tokenize(f"{chunk['path']} {chunk['title']}", frozenset()))

        matching_tokens = (set(query_tokens) & metadata_tokens)
        metadata_bonus = META_BONUS_PER_MATCH * len(matching_tokens)
        final_score = float(bm25_score) + metadata_bonus
        scored_chunks.append((final_score, chunk))

    return scored_chunks

def _sort_scored_chunks(
    chunks: list[ScoredChunk],
) -> list[ScoredChunk]:
    return sorted(chunks, key=lambda item: item[0], reverse=True)

def _get_top(
    chunks: list[ScoredChunk],
    limit: int = TOP_LIMIT,
) -> list[Chunk]:
    selected_top: list[Chunk] = []
    already_used_paths: set[str] = set()

    for _, chunk in chunks:
        if chunk['path'] in already_used_paths:
            continue

        selected_top.append(chunk)
        already_used_paths.add(chunk['path'])

        if len(selected_top) == limit:
            break

    return selected_top

SYSTEM_PROMPT = '''
    Ты - опытный эксперт поддержки Яндекс Метрики. Отвечай только на основании CONTEXT.
    Если в CONTEXT нет ответа, честно сообщи об этом, не придумывай информацию.
    Дай один развернутый, полноценный и исчерпывающий ответ, без своих рассуждений,
    но строго в пределах 2-3 абзацев (не более 150 слов).
    Проводи мысль до конца, избегай "воды" и лишних вступлений.
    Указывай использованные источники в формате path=...
'''

def _build_prompt(
    question: str,
    chunks: list[Chunk],
) -> str:

    context_parts = []

    for number, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{number}] path={chunk['path']}\n"
            f"{chunk['text']}"
        )

    context = '\n\n'.join(context_parts)

    prompt = (
        f"CONTEXT\n\n"
        f"{context}\n\n"
        f"QUESTION\n\n"
        f"{question}"
    )

    return prompt

def _generate_answer(user_prompt: str, system_prompt: str) -> tuple[str, float]:
    api_key = os.getenv('LLM_API_KEY', '')
    base_url = os.getenv('LLM_BASE_URL', 'https://llm.api.cloud.yandex.net/v1')
    model = os.getenv('LLM_MODEL', '')

    client = OpenAI(api_key=api_key, base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
        temperature=0,
        max_tokens=3000,
    )

    answer = response.choices[0].message.content or ''
    usage = response.usage

    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0

    cost_rub = _calculate_cost(
        prompt_tokens,
        completion_tokens,
        PRICE_PER_1K_RUB,
    )

    return answer, cost_rub

def ask(question: str) -> Answer:

    scored_chunks = _get_scored_chunks(
        question,
        INDEX,
        QUERY_STOPWORDS,
    )

    sorted_chunks = _sort_scored_chunks(scored_chunks)
    top_chunks = _get_top(sorted_chunks, TOP_LIMIT)

    prompt = _build_prompt(question, top_chunks)

    answer, cost_rub = _generate_answer(prompt, SYSTEM_PROMPT)

    answer_dict: Answer = {
        "answer": answer,
        'sources': [
            chunk['path']
            for chunk in top_chunks
        ],
        "cost_rub": cost_rub }

    return answer_dict
