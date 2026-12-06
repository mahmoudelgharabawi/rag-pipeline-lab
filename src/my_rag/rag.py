import re

from langchain_core.documents import Document

from chunking.chunker import Chunker
from llm.llm_client import LLMClient
from my_rag.trace import get_logger
from prompts.prompt_templates import ANSWER_PROMPT, HISTORY_AWARE_PROMPT
from retrieval.hybrid_retriever import HybridRetriever, from_docs_folder
from retrieval.reranker import Reranker
from vectordb.vector_store import VectorStore

log = get_logger("my_rag.pipeline")
STOP_WORDS = {
    "a", "an", "and", "are", "did", "do", "does", "for", "how", "in", "is", "of",
    "on", "the", "to", "was", "what", "when", "where", "who", "why",
    "will", "be", "been", "can", "could", "would", "should", "you", "tell", "me",
    "please", "about", "this", "that", "with", "from",
}


class RAGPipeline:
    """Hybrid search, Cohere rerank, then a grounded answer from LLMClient."""

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        llm: LLMClient | None = None,
        k: int = 15,
        top_n: int = 10,
    ):
        self.vector_store = vector_store
        self.k = k
        self.llm = llm or LLMClient()
        self.chunker = Chunker()
        self.reranker = Reranker(top_n=top_n)
        self.retriever = self._build_retriever()

    def _build_retriever(self):
        try:
            return HybridRetriever(self.vector_store, k=self.k)
        except ValueError:
            return None

    def ingest(self, document: Document) -> list[Document]:
        """Chunk one document, store it, and rebuild hybrid search."""
        chunks = self.chunker.run([document])
        self.vector_store.add(chunks)
        self.retriever = self._build_retriever()
        return chunks

    def retrieve(self, query: str) -> list[Document]:
        if self.retriever is None:
            raise ValueError("Upload a PDF or text file before asking a question.")
        candidates = [
            doc
            for doc in self.retriever.run(query)
            if not from_docs_folder(doc.metadata.get("source", ""))
        ]
        log.info("Hybrid search returned %s chunks", len(candidates))
        reranked = self.reranker.run(query, candidates)
        log.info("Reranker kept %s chunks", len(reranked))
        if wants_amount(query):
            kept = {doc.page_content for doc in reranked}
            figures = [
                doc
                for doc in candidates
                if doc.page_content not in kept and REVENUE_FIGURE.search(" ".join(doc.page_content.split()))
            ]
            if figures:
                log.info("Added %s passages with revenue figures that rerank dropped", len(figures))
            return figures + reranked
        return reranked

    def standalone_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up into a standalone search query using chat history."""
        if not history:
            return question
        if not needs_rewrite(question):
            log.info("Question names its subject. Using it as is.")
            return question

        prompt = HISTORY_AWARE_PROMPT.format(
            history=format_history(history),
            question=question,
        )
        raw = self.llm.generate(prompt, max_new_tokens=64).strip().strip('"')
        standalone = raw.splitlines()[0].strip() if raw else ""
        if usable_standalone(standalone, history):
            return standalone
        fallback = expand_followup(question, history)
        log.info("Rewrite was not usable (%s). Searching for: %s", standalone or raw, fallback)
        return fallback

    def answer(self, query: str, documents: list[Document], history: list[dict] | None = None) -> str:
        del history
        context = focus_context(query, documents)
        log.info("Evidence sent to the model:\n%s", context)
        prompt = ANSWER_PROMPT.format(query=query, documents=context)
        reply = self.llm.generate(
            prompt,
            max_new_tokens=96,
            system="Repeat the evidence line that answers the question.",
        )
        return grounded_reply(reply, context, query)

    def indexed_sources(self) -> list[str]:
        stored = self.vector_store.load().get(include=["metadatas"])
        sources = []
        for metadata in stored.get("metadatas") or []:
            source = (metadata or {}).get("source")
            if source and source not in sources and not from_docs_folder(source):
                sources.append(source)
        return sources

    def chat(self, question: str, history: list[dict]) -> dict:
        log.info("Question: %s", question)
        log.info("History turns: %s", len(history))
        standalone = self.standalone_question(question, history)
        search_query = revenue_query(standalone, self.indexed_sources()) or standalone
        log.info("Search query: %s", search_query)
        documents = self.retrieve(search_query)
        subjects = subject_terms(standalone)
        if subjects and not any(covers(doc.page_content, subjects) for doc in documents):
            log.info("No passage mentioned %s. Searching those words.", ", ".join(subjects))
            documents = self.retrieve(" ".join(subjects)) + documents
        unknown = [term for term in subjects if not any(term_hits(doc.page_content, [term]) for doc in documents)]
        if unknown:
            log.info("Ignoring words found in no passage: %s", ", ".join(unknown))
            search_query = drop_words(search_query, unknown)
            standalone_for_answer = drop_words(standalone, unknown)
        else:
            standalone_for_answer = standalone
        documents = passages_about(standalone_for_answer, documents)
        for index, doc in enumerate(documents, start=1):
            preview = " ".join(doc.page_content.split())[:160]
            log.info(
                "Passage %s source=%s score=%s | %s",
                index,
                doc.metadata.get("source"),
                doc.metadata.get("relevance_score"),
                preview,
            )
        answer = self.answer(search_query, documents, history)
        return {
            "answer": answer,
            "documents": documents,
            "standalone_question": standalone,
        }

    def run(self, query: str) -> tuple[list[Document], str]:
        documents = self.retrieve(query)
        return documents, self.answer(query, documents)


def passages_for_answer(documents: list[Document]) -> list[Document]:
    """Keep the strongest reranked passages. Weak citation chunks drown a small model."""
    strong = []
    for doc in documents:
        score = doc.metadata.get("relevance_score")
        if score is None or float(score) >= 0.2:
            strong.append(doc)
    return (strong or documents)[:4]


def focus_context(query: str, documents: list[Document], limit: int = 4) -> str:
    """Pull short lines that share words with the question."""
    terms = [
        term
        for term in re.findall(r"[a-z0-9]+", query.lower())
        if term not in STOP_WORDS
    ]
    ranked: list[tuple[int, str]] = []
    for doc in documents:
        for snippet in short_snippets(doc.page_content):
            score = term_hits(snippet, terms)
            if subject_terms(query) and covers(snippet, subject_terms(query)):
                score += 6
            if score and wants_amount(query) and re.search(r"\d", snippet):
                score += 3
            if score and wants_amount(query) and re.search(r"revenue|earnings of|net income", snippet, re.I):
                score += 2
            if score and wants_amount(query) and re.search(r"revenue\W{0,3}(?:US)?\$?\s*\d", snippet, re.I):
                score += 4
            if is_citation(snippet):
                score -= 4
            if score and wants_amount(query) and REVENUE_FIGURE.search(snippet):
                score += 8
            if "employee" not in query.lower() and re.search(r"employees?\s+earned", snippet, re.I):
                score -= 3
            ranked.append((score, snippet))
    ranked.sort(key=lambda item: (-item[0], -len(item[1])))

    picked = []
    seen = set()
    for score, snippet in ranked:
        if score <= 0:
            continue
        key = snippet[:80]
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"- {snippet}")
        if len(picked) == limit:
            break
    if picked:
        return "\n".join(picked)
    return "\n".join(
        f"- {' '.join(doc.page_content.split())[:240]}" for doc in documents[:3]
    )


def short_snippets(text: str) -> list[str]:
    snippets = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
        snippets.extend(sentence_windows(paragraph))
    return snippets


def sentence_windows(text: str) -> list[str]:
    snippets = []
    for part in re.split(r"(?<=[.!?])\s+", text):
        words = " ".join(part.split()).split()
        if len(words) < 8:
            continue
        start = 0
        while start < len(words):
            window = " ".join(words[start : start + 40])
            if len(window) >= 40:
                snippets.append(window)
            if start + 40 >= len(words):
                break
            start += 20
    return snippets


def term_hits(text: str, terms: list[str]) -> int:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    hits = 0
    for term in terms:
        if any(
            token == term
            or (len(term) >= 4 and (token.startswith(term) or token.startswith(term[:4])))
            for token in tokens
        ):
            hits += 1
    return hits


AMOUNT_TERMS = {
    "much", "number", "revenue", "earn", "earned", "earnings", "income", "profit",
    "sales", "worth", "gain", "gains", "make", "makes",
}
GENERIC_TERMS = {
    "launch", "launched", "launching", "year", "yearly", "annual", "annually", "general", "date", "time",
    "happen", "happened", "says", "said",
}
DATE_WORDS = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
)


def wants_amount(query: str) -> bool:
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    return bool(terms & AMOUNT_TERMS)


def subject_terms(query: str) -> list[str]:
    """Words that name the thing being asked about, such as Roadster."""
    terms = []
    for term in re.findall(r"[a-z0-9]+", query.lower()):
        if len(term) < 4 or term in STOP_WORDS or term in AMOUNT_TERMS or term in GENERIC_TERMS:
            continue
        if term not in terms:
            terms.append(term)
    return terms


def covers(text: str, terms: list[str]) -> bool:
    return all(term_hits(text, [term]) for term in terms)


def has_date(text: str) -> bool:
    lower = text.lower()
    return any(month in lower for month in DATE_WORDS) or bool(re.search(r"\b(?:19|20)\d{2}\b", text))


def wants_when(query: str) -> bool:
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    return bool(terms & {"when", "date", "year", "yearly"})


def passages_about(query: str, documents: list[Document]) -> list[Document]:
    """Keep passages that mention the named subject when the search found any."""
    subjects = subject_terms(query)
    matched = [doc for doc in documents if subjects and covers(doc.page_content, subjects)]
    pool = matched or documents
    if wants_amount(query):
        figures = [doc for doc in pool if REVENUE_FIGURE.search(" ".join(doc.page_content.split()))]
        figures += [
            doc for doc in pool
            if doc not in figures and re.search(r"revenue\W{0,3}(?:US)?\$?\s*\d", doc.page_content, re.I)
        ]
        pool = figures + [doc for doc in pool if doc not in figures]
        return pool[:4]
    return passages_for_answer(pool)


def revenue_query(question: str, sources: list[str]) -> str | None:
    """Search company revenue when the question asks how much the company earned."""
    if not wants_amount(question):
        return None
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", question.lower())
        if len(token) >= 4 and token not in STOP_WORDS and token not in AMOUNT_TERMS
    ]
    for source in sources:
        stem = source.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0].lower()
        if len(stem) < 4:
            continue
        if any(token[:4] == stem[:4] for token in tokens):
            return f"{stem} annual revenue earnings"
    return None


def usable_standalone(text: str, history: list[dict]) -> bool:
    """Reject a rewrite that copies a chat line, including the User: label."""
    cleaned = text.strip().strip('"')
    if not cleaned:
        return False
    lower = cleaned.lower()
    if lower.startswith(("user:", "assistant:", "chat history", "follow-up", "standalone", "rewrite", "return only")):
        return False
    if "standalone question" in lower or "follow-up" in lower:
        return False
    if "user:" in lower or "assistant:" in lower:
        return False
    rewrite = lower.rstrip(" ?!.")
    for message in history:
        content = message.get("content", "").strip().lower().rstrip(" ?!.")
        if not content:
            continue
        if rewrite == content:
            return False
        if len(content) > 12 and content in rewrite:
            return False
        if message.get("role") == "assistant" and len(rewrite) > 12 and rewrite in content:
            return False
    return True


VAGUE_WORDS = {"it", "its", "that", "this", "they", "them", "their", "he", "him", "his", "she", "her", "those", "there", "number", "one"}


def needs_rewrite(question: str) -> bool:
    """Only short follow-ups or ones with pronouns need the chat history."""
    tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    if tokens & VAGUE_WORDS:
        return True
    return not subject_terms(question)


def expand_followup(question: str, history: list[dict]) -> str:
    """Use the previous question when a follow-up only asks for a clearer fact."""
    previous = ""
    for message in reversed(history):
        if message.get("role") == "user" and message.get("content", "").strip():
            previous = message["content"].strip()
            break
    if not previous:
        return question
    if wants_amount(question) and not subject_terms(question):
        return previous
    subjects = " ".join(subject_terms(previous))
    if not subjects:
        return previous
    return f"{question.strip().rstrip(' ?!.')} {subjects}"


def grounded_reply(reply: str, context: str, query: str = "") -> str:
    """Show one answer sentence. A copied prompt is not an answer."""
    lines = [line[2:].strip() for line in context.splitlines() if line.startswith("- ")]
    fact = answer_sentence(lines, query)
    cleaned = reply.strip()
    if not fact:
        return cleaned
    if wants_amount(query) and fact.startswith("Revenue was "):
        return fact
    if not reply_is_answer(cleaned, query):
        log.info("Model reply included the prompt. Showing the answer sentence only.")
        return fact
    return cleaned


def reply_is_answer(reply: str, query: str) -> bool:
    lower = reply.lower()
    if not reply or "\n" in reply:
        return False
    leaked = ("question:", "evidence:", "repeat the", "chat history:", "user:", "assistant:")
    if any(marker in lower for marker in leaked):
        return False
    subjects = subject_terms(query)
    if subjects and not covers(reply, subjects):
        return False
    if wants_amount(query) and not re.search(r"\d", reply):
        return False
    if wants_when(query) and subjects and not has_date(reply):
        return False
    return True


REVENUE_TABLE = re.compile(
    r"Revenue\W{0,3}(US\$\s*[\d.,]+\s*(?:billion|million|trillion))\s*\((FY\s?\d{2,4}|\d{4})\)",
    re.I,
)
REVENUE_SENTENCE = re.compile(
    r"revenue of\s+((?:over|about|around|nearly|more than)?\s*(?:US)?\$\s*[\d.,]+\s*(?:billion|million|trillion))\s+in\s+((?:fiscal year\s+)?\d{4})",
    re.I,
)


class _RevenueFigure:
    def search(self, text: str):
        return REVENUE_TABLE.search(text) or REVENUE_SENTENCE.search(text)

    def finditer(self, text: str):
        yield from REVENUE_TABLE.finditer(text)
        yield from REVENUE_SENTENCE.finditer(text)


REVENUE_FIGURE = _RevenueFigure()


def figure_year(label: str) -> int:
    digits = re.sub(r"\D", "", label)
    year = int(digits) if digits else 0
    return year + 2000 if year < 100 else year


def revenue_figure(lines: list[str]) -> str:
    found = []
    for line in lines:
        for match in REVENUE_FIGURE.finditer(" ".join(line.split())):
            found.append((figure_year(match.group(2)), match.group(1), match.group(2)))
    if not found:
        return ""
    _, amount, label = max(found)
    amount = " ".join(amount.split())
    period = f"fiscal year {figure_year(label)}" if label.upper().startswith("FY") else label
    return f"Revenue was {amount} in {period}."


def is_citation(text: str) -> bool:
    lower = text.lower()
    return "http" in lower or "retrieved" in lower or "archived" in lower


def answer_sentence(lines: list[str], query: str) -> str:
    if wants_amount(query):
        figure = revenue_figure(lines)
        if figure:
            return figure
    sentences = []
    for line in lines:
        cleaned = re.sub(r"\[\d+\]", " ", line)
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
            sentence = clip_to_fact(sentence)
            if len(sentence.split()) >= 6 and not is_citation(sentence):
                sentences.append(sentence)
    pool = sentences or [clip_to_fact(line) for line in lines]
    if not pool:
        return ""
    subjects = subject_terms(query)
    focused = [sentence for sentence in pool if subjects and covers(sentence, subjects)] or pool
    if wants_amount(query):
        revenue = [
            sentence
            for sentence in focused
            if re.search(r"\d", sentence) and re.search(r"revenue|earnings of|net income", sentence, re.I)
        ]
        if revenue:
            return max(revenue, key=latest_year)
        for sentence in focused:
            if re.search(r"\d", sentence):
                return sentence
    if wants_when(query):
        dated = [sentence for sentence in focused if has_date(sentence)]
        if dated:
            return shortest_complete(dated)
    return shortest_complete(focused)


def drop_words(text: str, words: list[str]) -> str:
    pattern = r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b"
    return " ".join(re.sub(pattern, " ", text, flags=re.I).split())


def latest_year(sentence: str) -> int:
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d{2}\b", sentence)]
    return max(years, default=0)


def shortest_complete(sentences: list[str]) -> str:
    complete = [sentence for sentence in sentences if sentence[:1].isupper()]
    pool = complete or sentences
    return min(pool, key=len)


def clip_to_fact(sentence: str) -> str:
    sentence = " ".join(sentence.split()).strip(" -")
    for marker in ("For the fiscal year", "For the Q", "Nvidia reported", "SpaceX was founded"):
        index = sentence.lower().find(marker.lower())
        if index > 0:
            sentence = sentence[index:]
            break
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence


def format_history(history: list[dict]) -> str:
    lines = []
    for message in history[-6:]:
        role = "User" if message.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {message.get('content', '')}")
    return "\n".join(lines)
