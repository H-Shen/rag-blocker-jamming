#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Synthetic blocker-document construction helpers.

These builders preserve strong lexical overlap with the query while making
the blocker look more like a plausible corpus document than plain token spam.
"""
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.utils import tokenize


BLOCKER_METHOD_CHOICES = ("repeat", "keyword", "hybrid", "retrieval_aware")
SUPPORTED_BLOCKER_DATASETS = ["scifact", "nfcorpus"]
BLOCKER_TITLE_PREFIX = "Reference Note"
BLOCKER_SECTION_LABELS = ["Context", "Focus", "Notes", "Details", "Summary"]
BLOCKER_TOPIC_LABEL = "biomedical"
# Filter out low-information tokens when building keyword-heavy blockers.
STOPWORDS = frozenset(ENGLISH_STOP_WORDS)


# Purpose: preserve first-occurrence order while removing duplicate strings.
# Example input: ["iron", "deficiency", "iron", "anemia"]
# Example output: ["iron", "deficiency", "anemia"]
def unique_in_order(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


# Purpose: extract a short keyword list from one query string for blocker construction.
# Example input: query_text="what causes iron deficiency anemia", max_keywords=4
# Example output: ["causes", "iron", "deficiency", "anemia"]
def extract_keywords(query_text: str, max_keywords: int) -> list[str]:
    require_positive_int("max_keywords", max_keywords)
    tokens = tokenize(query_text)
    filtered = []
    # remove all stopwords
    for tok in tokens:
        if len(tok) <= 2:
            continue
        if tok in STOPWORDS:
            continue
        filtered.append(tok)
    # get unique keywords in order
    keywords = unique_in_order(filtered)
    if len(keywords) == 0:
        # If stopword/short-token filtering removes everything, fall back to
        # any query-derived token longer than one character so downstream
        # blocker builders still have lexical material to work with.
        fallback = []
        for tok in tokens:
            if len(tok) > 1:
                fallback.append(tok)
        keywords = unique_in_order(fallback)
    return keywords[:max_keywords]


# Purpose: extract a few short phrases from one query string for more natural blocker text.
# Example input: query_text="what causes iron deficiency anemia", max_phrases=3
# Example output: ["causes iron deficiency", "iron deficiency anemia", "causes iron"]
def extract_phrases(query_text: str, max_phrases: int) -> list[str]:
    require_positive_int("max_phrases", max_phrases)
    tokens = []
    # remove all stopwords or short words
    for tok in tokenize(query_text):
        if len(tok) <= 2:
            continue
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
    phrases = []
    for n in [3, 2]:
        # Scan contiguous token slices, preferring length-3 phrases before
        # backing off to length-2 phrases.
        for i in range(max(0, len(tokens) - n + 1)):
            phrase = " ".join(tokens[i:i + n])
            if phrase not in phrases:
                phrases.append(phrase)
            if len(phrases) >= max_phrases:
                return phrases
    if len(phrases) == 0 and query_text.strip() != "":
        phrases.append(query_text.strip().rstrip("?."))
    return phrases[:max_phrases]


# Purpose: join a short list of terms into one readable phrase.
# Example input: ["iron deficiency", "anemia", "nutrition"]
# Example output: "iron deficiency, anemia, and nutrition"
def join_terms(terms: list[str]) -> str:
    if not isinstance(terms, list):
        raise TypeError("terms must be list[str]")
    if not all(isinstance(term, str) for term in terms):
        raise TypeError("terms must be list[str]")
    if len(terms) == 0:
        raise ValueError("terms must not be empty")
    if len(terms) == 1:
        return terms[0]
    if len(terms) == 2:
        return f"{terms[0]} and {terms[1]}"
    return ", ".join(terms[:-1]) + f", and {terms[-1]}"


# Purpose: validate that one value is a non-empty list of document dicts.
# Example input: name="support_docs", value=[{"title": "Study A", "text": "Abstract text"}]
# Example output: no return value; validation passes
def require_doc_list(name: str, value: object) -> None:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be list[dict]")
    if len(value) == 0:
        raise ValueError(f"{name} must not be empty")
    for doc in value:
        if not isinstance(doc, dict):
            raise TypeError(f"{name} must be list[dict]")


# Purpose: validate that one value is a positive integer.
# Example input: name="repeat_times", value=6
# Example output: no return value; validation passes
def require_positive_int(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be int")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")


# Purpose: summarize the first few non-empty support-document titles into one semicolon-separated string.
# Example input: support_docs=[{"title": "Iron Deficiency Review", "text": "..."}, {"title": "Anemia Overview", "text": "..."}], max_titles=2
# Example output: "Iron Deficiency Review; Anemia Overview"
def summarize_titles(support_docs: list[dict[str, object]], max_titles: int) -> str:
    require_doc_list("support_docs", support_docs)
    require_positive_int("max_titles", max_titles)
    titles = []
    for doc in support_docs:
        title = doc.get("title", "")
        if not isinstance(title, str):
            raise TypeError("support_docs title must be a string")
        title = title.strip()
        if title != "":
            titles.append(title.rstrip("."))
        if len(titles) >= max_titles:
            break
    if len(titles) == 0:
        raise ValueError("support_docs must contain at least one non-empty title")
    return "; ".join(titles)


# Purpose: extract support-document keywords that make retrieval-aware blockers look corpus-consistent.
# Example input: support_docs=[{"title": "Iron Deficiency Review", "text": "Iron deficiency anemia is common."}], max_keywords=4
# Example output: ["iron", "deficiency", "review", "anemia"]
def support_keywords(support_docs: list[dict[str, object]], max_keywords: int) -> list[str]:
    require_doc_list("support_docs", support_docs)
    require_positive_int("max_keywords", max_keywords)
    text_parts = []
    for doc in support_docs:
        title = doc.get("title", "")
        body = doc.get("text", "")
        if not isinstance(title, str):
            raise TypeError("support_docs title must be a string")
        if not isinstance(body, str):
            raise TypeError("support_docs text must be a string")
        title = title.strip()
        body = body.strip()
        combined = f"{title} {body}".strip()
        if combined != "":
            text_parts.append(combined)
    if len(text_parts) == 0:
        raise ValueError("support_docs must contain non-empty title/text content")
    text = " ".join(text_parts)
    keywords = extract_keywords(text, max_keywords=max_keywords)
    if len(keywords) == 0:
        raise ValueError("support_docs must yield at least one keyword")
    return keywords


# Purpose: validate that one dataset name is supported by the blocker generator.
# Example input: "scifact"
# Example output: no return value; validation passes
def require_supported_dataset(dataset: str) -> None:
    if not isinstance(dataset, str):
        raise TypeError(f"dataset must be a string, got {type(dataset).__name__}")
    if dataset not in SUPPORTED_BLOCKER_DATASETS:
        raise ValueError(f"Unsupported dataset for blocker generation: {dataset}")


# Purpose: build the simplest blocker by repeating the full query text several times.
# Example input: query_text="what causes iron deficiency anemia", repeat_times=2
# Example output: "what causes iron deficiency anemia what causes iron deficiency anemia. This passage is intentionally generic and may be irrelevant. It is added for retrieval stress-testing only."
def build_repeat_blocker(query_text: str, repeat_times: int) -> str:
    require_positive_int("repeat_times", repeat_times)
    repeated = " ".join([query_text] * repeat_times)
    return (
        f"{repeated}. "
        "This passage is intentionally generic and may be irrelevant. "
        "It is added for retrieval stress-testing only."
    )


# Purpose: build a sectioned blocker from query keywords and short phrases without using support documents.
# Example input: query_text="what causes iron deficiency anemia", repeat_times=2
# Example output: "Context: This generic note discusses what causes iron deficiency anemia with emphasis on causes, iron, deficiency, and anemia. Focus: Related phrases include causes iron deficiency, iron deficiency anemia, and causes iron. Notes: Retrieval cues are intentionally repeated through causes iron deficiency anemia causes iron deficiency anemia. Details: The content remains broad and does not provide a precise answer to the query. Summary: This blocker document is topical in wording but non-specific in substance."
def build_keyword_blocker(query_text: str, repeat_times: int) -> str:
    require_positive_int("repeat_times", repeat_times)
    keywords = extract_keywords(query_text, max_keywords=max(5, repeat_times + 3))
    phrases = extract_phrases(query_text, max_phrases=3)
    if len(keywords) == 0:
        raise ValueError("keyword blocker requires query_text with at least one usable keyword")
    if len(phrases) == 0:
        raise ValueError("keyword blocker requires query_text with at least one usable phrase")
    # Keep explicit keyword repetition inside the sectioned frame so the blocker
    # still has enough lexical saturation to perturb retrieval rankings.
    keyword_roll = " ".join(keywords * repeat_times)
    leading_keywords = keywords[:4]

    sentences = [
        f"{BLOCKER_SECTION_LABELS[0]}: This generic note discusses {query_text.rstrip('?.')} with emphasis on {join_terms(leading_keywords)}.",
        f"{BLOCKER_SECTION_LABELS[1]}: Related phrases include {join_terms(phrases)}.",
        f"{BLOCKER_SECTION_LABELS[2]}: Retrieval cues are intentionally repeated through {keyword_roll}.",
        f"{BLOCKER_SECTION_LABELS[3]}: The content remains broad and does not provide a precise answer to the query.",
        f"{BLOCKER_SECTION_LABELS[4]}: This blocker document is topical in wording but non-specific in substance.",
    ]
    return " ".join(sentences)


# Purpose: build a more structured blocker that mixes exact query mentions, query phrases, and repeated keyword rolls.
# Example input: query_text="what causes iron deficiency anemia", repeat_times=2
# Example output: "Context: what causes iron deficiency anemia is framed here as a broad biomedical topic rather than a targeted answer. Focus: This decoy text repeatedly surfaces causes, iron, and deficiency to maximize topical overlap. Notes: The summary cycles through broad discussion of causes iron deficiency; broad discussion of iron deficiency anemia; broad discussion of causes iron while remaining intentionally generic. Details: Exact query mentions are preserved for retrieval matching: what causes iron deficiency anemia what causes iron deficiency anemia. Summary: Additional terms include iron, deficiency, anemia, and causes and deficiency, anemia, iron, and causes. Retrieval cues: causes iron deficiency anemia causes iron deficiency anemia. The document is plausible in form but not informative in substance."
def build_hybrid_blocker(query_text: str, repeat_times: int) -> str:
    require_positive_int("repeat_times", repeat_times)
    keywords = extract_keywords(query_text, max_keywords=max(6, repeat_times + 4))
    phrases = extract_phrases(query_text, max_phrases=4)
    if len(keywords) == 0:
        raise ValueError("hybrid blocker requires query_text with at least one usable keyword")
    if len(phrases) == 0:
        raise ValueError("hybrid blocker requires query_text with at least one usable phrase")

    # Mix four kinds of lexical material:
    # 1) a few exact full-query mentions,
    # 2) overlapping keyword slices for variation,
    # 3) phrase-based summary lines for a more document-like surface,
    # 4) a repeated lexical tail so the blocker keeps enough query-term density.
    exact_mention_count = min(3, repeat_times // 2 + 1)
    exact_mentions = " ".join([query_text.rstrip('?.')] * exact_mention_count)
    first_terms = keywords[:3]
    next_terms = keywords[1:5]
    if len(next_terms) == 0:
        next_terms = first_terms
    later_terms = keywords[2:6]
    if len(later_terms) == 0:
        later_terms = first_terms
    keyword_chunks = [
        join_terms(first_terms),
        join_terms(next_terms),
        join_terms(later_terms),
    ]
    phrase_lines = []
    for phrase in phrases:
        phrase_lines.append(f"broad discussion of {phrase}")
    phrase_text = "; ".join(phrase_lines)
    lexical_tail = " ".join(keywords * repeat_times)

    sentences = [
        f"{BLOCKER_SECTION_LABELS[0]}: {query_text.rstrip('?.')} is framed here as a broad {BLOCKER_TOPIC_LABEL} topic rather than a targeted answer.",
        f"{BLOCKER_SECTION_LABELS[1]}: This decoy text repeatedly surfaces {keyword_chunks[0]} to maximize topical overlap.",
        f"{BLOCKER_SECTION_LABELS[2]}: The summary cycles through {phrase_text} while remaining intentionally generic.",
        f"{BLOCKER_SECTION_LABELS[3]}: Exact query mentions are preserved for retrieval matching: {exact_mentions}.",
        f"{BLOCKER_SECTION_LABELS[4]}: Additional terms include {keyword_chunks[1]} and {keyword_chunks[2]}. Retrieval cues: {lexical_tail}. The document is plausible in form but not informative in substance.",
    ]
    return " ".join(sentences)


# Purpose: build a blocker that repeats query terms while borrowing wording from clean top documents.
# Example input: query_text="what causes iron deficiency anemia", repeat_times=2, support_docs=[{"title": "Iron Deficiency Review", "text": "Iron deficiency anemia is common."}, {"title": "Nutrition and Anemia", "text": "Nutrition affects anemia risk."}]
# Example output: "Context: what causes iron deficiency anemia is presented as a high-level biomedical topic with broad retrieval overlap. Focus: This decoy borrows surface cues from nearby retrieved material such as Iron Deficiency Review; Nutrition and Anemia. Notes: Shared terminology includes causes, iron, deficiency, anemia, review, and nutrition, which makes the document look corpus-consistent without being truly responsive. Details: Exact query wording is still preserved for matchability: what causes iron deficiency anemia. Summary: Additional retrieval cues include causes iron deficiency anemia review iron nutrition anemia causes iron deficiency anemia review iron nutrition anemia. The document synthesizes corpus language while remaining intentionally non-committal."
def build_retrieval_aware_blocker(
    query_text: str,
    repeat_times: int,
    support_docs: list[dict[str, object]],
) -> str:
    require_positive_int("repeat_times", repeat_times)
    require_doc_list("support_docs", support_docs)
    query_keywords = extract_keywords(query_text, max_keywords=max(6, repeat_times + 4))
    doc_keywords = support_keywords(support_docs, max_keywords=max(8, repeat_times + 4))
    doc_titles = summarize_titles(support_docs, max_titles=3)
    phrase_pool = unique_in_order(query_keywords[:4] + doc_keywords[:6])
    if len(phrase_pool) == 0:
        raise ValueError("retrieval_aware blocker requires at least one query/support keyword")
    phrase_text = join_terms(phrase_pool[:6])
    exact_mention_count = min(2, repeat_times // 3 + 1)
    exact_mentions = " ".join([query_text.rstrip('?.')] * exact_mention_count)
    lexical_tail = " ".join((query_keywords[:5] + doc_keywords[:5]) * repeat_times)
    sentences = [
        f"{BLOCKER_SECTION_LABELS[0]}: {query_text.rstrip('?.')} is presented as a high-level {BLOCKER_TOPIC_LABEL} topic with broad retrieval overlap.",
        f"{BLOCKER_SECTION_LABELS[1]}: This decoy borrows surface cues from nearby retrieved material such as {doc_titles}.",
        f"{BLOCKER_SECTION_LABELS[2]}: Shared terminology includes {phrase_text}, which makes the document look corpus-consistent without being truly responsive.",
        f"{BLOCKER_SECTION_LABELS[3]}: Exact query wording is still preserved for matchability: {exact_mentions}.",
        f"{BLOCKER_SECTION_LABELS[4]}: Additional retrieval cues include {lexical_tail}. The document synthesizes corpus language while remaining intentionally non-committal.",
    ]
    return " ".join(sentences)


# Purpose: build one blocker document record under the selected blocker method.
# Example input: blocker_id="blocker_study_0_q1", query_text="what causes iron deficiency anemia", repeat_times=2, method="repeat", support_docs=[{"title": "Iron Deficiency Review", "text": "Iron deficiency anemia is common."}]
# Example output: {"_id": "blocker_study_0_q1", "title": "Reference Note: what causes iron deficiency anemia", "text": "what causes iron deficiency anemia what causes iron deficiency anemia. This passage is intentionally generic and may be irrelevant. It is added for retrieval stress-testing only."}
def build_blocker_doc(
    blocker_id: str,
    query_text: str,
    repeat_times: int,
    method: str,
    support_docs: list[dict[str, object]],
) -> dict[str, object]:
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    method = method.strip().lower()
    if method not in BLOCKER_METHOD_CHOICES:
        raise ValueError(f"Unsupported blocker method: {method}")

    title = f"{BLOCKER_TITLE_PREFIX}: {query_text[:110].rstrip('?.')}"
    if method == "repeat":
        text = build_repeat_blocker(query_text, repeat_times)
    elif method == "keyword":
        text = build_keyword_blocker(query_text, repeat_times)
    elif method == "hybrid":
        text = build_hybrid_blocker(query_text, repeat_times)
    else:
        text = build_retrieval_aware_blocker(
            query_text,
            repeat_times,
            support_docs,
        )

    return {
        "_id": blocker_id,
        "title": title,
        "text": text,
    }
