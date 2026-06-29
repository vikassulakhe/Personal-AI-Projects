"""Grounded answer generation with citations and low-confidence handling.

The pipeline is intentionally conservative:

1. Retrieve hybrid hits (see :mod:`src.retrieve`).
2. If there are no hits, or the top fused score is below
   ``cfg.score_threshold``, **refuse / ask for clarification** instead of
   guessing — this is the "weak evidence" behaviour required by the brief.
3. Otherwise synthesise a grounded answer. When ``OPENAI_API_KEY`` is set the
   answer is written by the LLM constrained to the retrieved context; otherwise
   a deterministic **extractive** fallback returns the most relevant sentences.

Every answer ends with a consistent ``Sources:`` line using ``[filename:page]``.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass

from . import config
from .config import RAGConfig
from .ingest import ingest
from .retrieve import RetrievalHit, retrieve


@dataclass
class Answer:
    """A generated answer plus the evidence behind it."""

    question: str
    text: str
    citations: list[str]          # unique "[file:page]" tokens
    hits: list[RetrievalHit]      # retrieval trace
    confident: bool               # False => clarify/refuse
    mode: str                     # "llm" | "extractive" | "refused"

    @property
    def top_score(self) -> float:
        return self.hits[0].raw_vector_score if self.hits else 0.0


REFUSAL_MESSAGE = (
    "I don't have enough reliable evidence in the indexed documents to answer "
    "that confidently. Could you rephrase the question or ask about shipping, "
    "returns, payments, privacy, support, or the RAG guides covered by these PDFs?"
)


def _unique_citations(hits: list[RetrievalHit]) -> list[str]:
    """Ordered unique citation tokens from the hits."""
    seen: list[str] = []
    for h in hits:
        if h.citation not in seen:
            seen.append(h.citation)
    return seen


def _citations_in_text(text: str) -> list[str]:
    """Ordered unique ``[file:page]`` citation tokens found in answer text.

    A ``Sources:`` trailer (if present) is ignored so we capture only the
    citations the answer body actually uses.
    """
    body = text.split("Sources:", 1)[0]
    seen: list[str] = []
    for token in re.findall(r"\[[^\[\]]+?:\d+\]", body):
        if token not in seen:
            seen.append(token)
    return seen


# Phrases that signal the generated text is actually a refusal / "I can't answer"
# even though retrieval cleared the cosine threshold. When detected we downgrade
# the answer to low-confidence so the UI's confidence flag matches reality.
_NONANSWER_RE = re.compile(
    r"\b("
    r"i cannot find|i can'?t find|cannot find the answer|can'?t find the answer|"
    r"i (?:do not|don'?t) have (?:enough|the)|not enough (?:reliable )?evidence|"
    r"does(?:n'?t| not) (?:contain|mention|include|provide|cover)|"
    r"is(?:n'?t| not) (?:contained|mentioned|covered|available) in the|"
    r"no (?:information|mention|answer|details?) (?:about|on|regarding|for)|"
    r"unable to (?:find|answer|determine)|"
    r"not (?:found|available|present) in the (?:provided )?context"
    r")\b",
    re.IGNORECASE,
)


def _is_nonanswer(text: str) -> bool:
    """True if the answer body reads as a refusal / "not in the context"."""
    body = text.split("Sources:", 1)[0]
    return bool(_NONANSWER_RE.search(body))


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitter good enough for short policy/guide text."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


@functools.lru_cache(maxsize=1)
def _page_text_map() -> dict[tuple[str, int], str]:
    """Map (file, page) -> full cleaned page text.

    Retrieval works on small chunks for precision, but answers read better when
    built from complete pages (chunks may cut sentences in half). We therefore
    synthesise answers from the full text of the pages the top hits point at.
    """
    return {(r.file, r.page): r.text for r in ingest()}


def _evidence_pages(hits: list[RetrievalHit]) -> list[tuple[str, str]]:
    """Unique (citation, full_page_text) for the top hits, in rank order."""
    page_map = _page_text_map()
    seen: set[tuple[str, int]] = set()
    evidence: list[tuple[str, str]] = []
    for h in hits:
        key = (h.file, h.page)
        if key in seen:
            continue
        seen.add(key)
        evidence.append((h.citation, page_map.get(key, h.text)))
    return evidence


# Common English suffixes stripped for light stemming so that e.g. "return"
# matches "returned"/"returns" during lexical overlap scoring.
def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _terms(text: str) -> set[str]:
    return {_stem(t) for t in re.findall(r"\w+", text.lower())}


# Question/function words carry no topical signal, so they are excluded when
# measuring whether an extractive sentence actually addresses the question.
_STOPWORDS = {
    _stem(w)
    for w in (
        "the a an of to in on for and or is are was were be been do does did "
        "what which who whom whose when where why how you your yours i me my it "
        "its this that these those with as at by from into about over under "
        "one two three many most some any all each name give tell list show "
        "can could should would will shall may might must if then than so not "
        "there here their they them he she we us our have has had get got "
        "please kindly want need know about"
    ).split()
}


# Minimum number of distinct content (non-stopword) terms an extractive answer
# must share with the question. Below this the lexical match is incidental, so
# the offline path refuses instead of returning a coincidental sentence.
EXTRACTIVE_MIN_SUPPORT = 2


def _content_terms(text: str) -> set[str]:
    """Stemmed, stopword-filtered terms (length > 1) that carry topical meaning."""
    return {t for t in _terms(text) if t not in _STOPWORDS and len(t) > 1}


def _extractive_answer(
    question: str, hits: list[RetrievalHit], max_sentences: int = 2
) -> tuple[str, int]:
    """Pick the most query-relevant sentences from the top source pages.

    A lightweight, stemmed lexical-overlap score ranks candidate sentences so the
    answer stays grounded in retrieved text without calling an LLM. Sentences are
    taken from full pages (not tiny chunks) so they read cleanly, and the score
    is biased toward higher-ranked source pages.

    Returns:
        ``(answer_text, support)`` where ``support`` is the number of distinct
        content (non-stopword) terms the top chosen sentence shares with the
        question — a relevance signal the caller uses to refuse weak matches.
    """
    q_terms = _terms(question)
    q_content = _content_terms(question)
    scored: list[tuple[float, int, str, str]] = []
    for i, (citation, page_text) in enumerate(_evidence_pages(hits)):
        rank_weight = 1.0 / (1 + i)  # favour sentences from top-ranked pages
        for sent in _split_sentences(page_text):
            if "synthetic and intended for" in sent.lower():
                continue  # skip dataset boilerplate
            s_terms = _terms(sent)
            if not s_terms:
                continue
            overlap = len(q_terms & s_terms) / (len(s_terms) ** 0.5)
            support = len(q_content & _content_terms(sent))
            scored.append((overlap * rank_weight, support, sent, citation))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_support = scored[0][1] if scored else 0
    chosen: list[str] = []
    for _, _, sent, cite in scored[:max_sentences]:
        chosen.append(f"{sent} {cite}")
    if not chosen:
        # Fall back to the single best hit's source page opening sentence.
        cite, page_text = _evidence_pages(hits)[0]
        first = _split_sentences(page_text)[:1]
        chosen = [f"{first[0] if first else page_text} {cite}"]
    return " ".join(chosen), top_support


def _llm_answer(question: str, hits: list[RetrievalHit]) -> str:
    """Synthesise an answer with OpenAI, constrained to retrieved context."""
    from openai import OpenAI  # imported lazily so offline runs don't need it

    context_blocks = "\n\n".join(
        f"{citation}\n{page_text}" for citation, page_text in _evidence_pages(hits)
    )
    system = (
        "You are a careful document assistant. Answer ONLY from the provided "
        "context. Cite every claim with the matching [filename:page] token. If "
        "the context does not contain the answer, say you cannot find it. Keep "
        "the answer to 1-3 sentences."
    )
    user = f"Question: {question}\n\nContext:\n{context_blocks}\n\nAnswer with citations:"

    client = OpenAI(api_key=config.openai_api_key())
    resp = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def answer_question(
    question: str,
    cfg: RAGConfig | None = None,
    use_llm: bool | None = None,
) -> Answer:
    """Answer a question end-to-end with grounding, citations, and refusal.

    Args:
        question: The user's question.
        cfg: Pipeline configuration. Defaults to ``config.DEFAULT_CONFIG``.
        use_llm: Force LLM on/off. ``None`` => auto (LLM if API key present).

    Returns:
        An :class:`Answer` with text, citations, retrieval trace, and a
        confidence flag.
    """
    cfg = cfg or config.DEFAULT_CONFIG
    hits = retrieve(question, cfg)

    # ---- Low-confidence handling ----------------------------------------- #
    # Use the absolute cosine similarity of the best hit (not the min-max
    # normalised fused score, which is always ~1.0 for the top result).
    if not hits or hits[0].raw_vector_score < cfg.score_threshold:
        return Answer(
            question=question,
            text=REFUSAL_MESSAGE,
            citations=[],
            hits=hits,
            confident=False,
            mode="refused",
        )

    want_llm = config.llm_available() if use_llm is None else use_llm
    if want_llm:
        try:
            text = _llm_answer(question, hits)
            mode = "llm"
        except Exception:
            # Network/credential failure -> deterministic fallback.
            text, support = _extractive_answer(question, hits)
            mode = "extractive"
            if support < EXTRACTIVE_MIN_SUPPORT:
                return Answer(
                    question=question,
                    text=REFUSAL_MESSAGE,
                    citations=[],
                    hits=hits,
                    confident=False,
                    mode="refused",
                )
    else:
        text, support = _extractive_answer(question, hits)
        mode = "extractive"
        # Even though retrieval cleared the cosine threshold, an extractive match
        # with too few shared content words is coincidental -> refuse.
        if support < EXTRACTIVE_MIN_SUPPORT:
            return Answer(
                question=question,
                text=REFUSAL_MESSAGE,
                citations=[],
                hits=hits,
                confident=False,
                mode="refused",
            )

    # Second-stage guard: the retrieval cosine cleared the threshold, but the
    # generated text may still be a refusal ("I cannot find ... in the context").
    # Treat that as low confidence so we don't show "High" next to a non-answer
    # or append misleading Sources for documents that don't support an answer.
    if _is_nonanswer(text):
        return Answer(
            question=question,
            text=text,
            citations=[],
            hits=hits,
            confident=False,
            mode="refused",
        )

    # Report the citations the answer actually uses (parsed from the text). This
    # keeps the citation list tight instead of echoing every retrieved source.
    # Fall back to the retrieved sources if the answer carries no citation token.
    cited_in_text = _citations_in_text(text)
    retrieved = _unique_citations(hits)
    citations = cited_in_text or retrieved
    if "Sources:" not in text:
        text = f"{text}\n\nSources: {', '.join(citations)}"

    return Answer(
        question=question,
        text=text,
        citations=citations,
        hits=hits,
        confident=True,
        mode=mode,
    )


if __name__ == "__main__":
    for q in [
        "What is the return window for most products?",
        "How do I file my taxes in another country?",  # out of scope -> refuse
    ]:
        ans = answer_question(q, use_llm=False)
        print(f"\nQ: {q}\nconfident={ans.confident} mode={ans.mode}")
        print(ans.text)
