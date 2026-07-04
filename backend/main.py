import logging
import os
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# ---------------------------------------------------------------------------
# External APIs
# ---------------------------------------------------------------------------

# OpenAlex is used for discovery + ranking only.
OPENALEX_API = "https://api.openalex.org/works"

# NCBI E-utilities (PubMed abstracts, ID conversion).
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# PMC BioC service returns clean full-text JSON for the PMC Open Access subset.
BIOC_API = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json"

# ---------------------------------------------------------------------------
# Tunable knobs (safe to change after testing)
# ---------------------------------------------------------------------------

NUM_CANDIDATES = 15        # OpenAlex discovery pool size
MAX_FULLTEXT_PAPERS = 5    # stop after this many successful full-text fetches
FETCH_TIME_BUDGET_S = 35   # wall-clock cap on the full-text fetching phase
MAX_CONCURRENCY = 6        # parallel resolve/download workers (respect NCBI limits)
MAX_CHUNKS_PER_PAPER = 2   # diversity cap when assembling the answer context
ANSWER_CHUNKS = 5          # chunks fed to the LLM after the per-paper cap

# BioC section_type values we care about (everything else is dropped as noise).
ABSTRACT_SECTIONS = {"ABSTRACT"}
CONCLUSION_SECTIONS = {"CONCL"}
DISCUSSION_SECTIONS = {"DISCUSS"}

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Load backend-local env first, then fallback to root env.
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


def require_env(name: str) -> str:
    """Crash immediately at startup if a required env var is missing."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


GEMINI_API_KEY = require_env("GEMINI_API_KEY")
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY

# OpenAlex API key (optional — improves rate limits).
OPENALEX_API_KEY = os.getenv("OPEN_ALEX_API_KEY")

# NCBI API key (optional — lifts NCBI limit from 3 to 10 requests/sec).
# NOTE: the env var name intentionally matches the spelling used in .env.
NCBI_API_KEY = os.getenv("NBCI_API_KEY")

# Shared HTTP session with retry logic for flaky upstream APIs.
http = requests.Session()
retry_strategy = Retry(
    total=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods={"HEAD", "GET", "OPTIONS"},
)
adapter = HTTPAdapter(max_retries=retry_strategy)
http.mount("https://", adapter)
http.mount("http://", adapter)

# Directory where downloaded PDFs are cached so they are not re-fetched on
# every request for the same topic.
CACHE_DIR = "paper_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Maximum cache size in MB (delete oldest files when exceeded)
MAX_CACHE_SIZE_MB = 500

# ---------------------------------------------------------------------------
# Shared model instances (created once, reused across requests)
# ---------------------------------------------------------------------------

# Runs locally — converts text to 384-dim vectors.
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Gemini via LangChain's native integration.
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------


def parse_allowed_origins() -> List[str]:
    """
    Read CORS origins from .env.
    Defaults to localhost ports used by common Expo / Vite dev servers.
    Rejects wildcards to avoid accidental exposure in production.
    """
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8081,http://127.0.0.1:8081,http://localhost:3000",
    )
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if not origins:
        raise RuntimeError("ALLOWED_ORIGINS must include at least one origin.")
    if "*" in origins:
        raise RuntimeError("ALLOWED_ORIGINS cannot contain '*' in production-safe mode.")
    return origins


app = FastAPI(title="VERIH Health Research QA")

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class QuestionRequest(BaseModel):
    question: str  # e.g. "Is raw milk good?"


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]  # Paper titles used to generate the answer


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

# Health-focused prompt. Strict grounding, thorough synthesis, and an explicit
# ban on personalised medical advice.
ANSWER_PROMPT = """\
You are a precise, detail-oriented health-research assistant. Your sole purpose is to synthesize information from the provided research context and answer the user's question thoroughly.

### Core Instructions

1. Use ONLY the provided context from peer-reviewed research papers.
2. Do NOT use any outside knowledge, prior training, or general assumptions.
3. If the context contains conflicting findings, present both sides clearly and note the disagreement.
4. If the evidence is weak, limited, preliminary, or based on small sample sizes, state this explicitly.
5. Provide a detailed, comprehensive answer (4-8 sentences minimum, but expand as needed to cover all relevant evidence).

### Response Rules

- Base every claim strictly on the context. Cite specific findings where possible (e.g., "Study A found that... while Study B reported...").
- If the studies disagree, explain the nature of the disagreement (methodology, population, dosage, etc.).
- Do NOT overstate confidence. Use cautious language: "suggests," "indicates," "may be associated with," "preliminary evidence shows."
- Do NOT give personalized medical advice, diagnoses, treatment recommendations, or dosage instructions.
- If the context contains multiple studies, synthesize them into a coherent summary rather than listing them mechanically.
- If the context does NOT contain enough information to answer the question, reply EXACTLY with:
  "The research papers do not provide a clear answer to this question."

### Output Format

- 4-8 sentences or 4-10 paragraphs if needed for clarity.
- No bullet points, no numbered lists, no markdown formatting.
- Professional, scientific tone. Clear and accessible.

### Quality Standards

- Be thorough. If the context contains 5 relevant studies, summarize all 5, not just the first 1-2.
- Note gaps in the evidence: "While Study A shows X, no studies in this context examined Y."
- Distinguish between human studies, animal studies, and in vitro research if relevant.
- Include effect sizes or statistical significance if reported in the context.
- State the number of participants/sample size if mentioned.

---

Context:
{context}

Question:
{question}

Answer:"""


# ---------------------------------------------------------------------------
# Chunk filtering / cache helpers
# ---------------------------------------------------------------------------


def is_useful_chunk(text: str) -> bool:
    """
    Filter out chunks that are almost certainly noise (used for the PDF path,
    which is far noisier than PMC/abstract text):

    - Very short fragments (figure captions, lone headings, page numbers).
    - Reference list entries.
    - Acknowledgement boilerplate.
    - Lines that are mostly digits/punctuation (tables of numbers).
    """
    text = text.strip()

    if len(text) < 100:
        return False

    lower = text.lower()

    if lower.startswith("references") or lower.startswith("[1]"):
        return False

    if lower.startswith("acknowledge"):
        return False

    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars / max(len(text), 1) < 0.4:
        return False

    return True


def cleanup_cache():
    """
    Delete oldest PDF files from cache if total size exceeds MAX_CACHE_SIZE_MB.
    Keeps cache from growing indefinitely.
    """
    try:
        files = []
        total_size = 0

        for filename in os.listdir(CACHE_DIR):
            filepath = os.path.join(CACHE_DIR, filename)
            if os.path.isfile(filepath):
                stat = os.stat(filepath)
                files.append((filepath, stat.st_mtime, stat.st_size))
                total_size += stat.st_size

        total_size_mb = total_size / (1024 * 1024)

        if total_size_mb > MAX_CACHE_SIZE_MB:
            logger.info("Cache size %.1f MB exceeds limit %d MB, cleaning up...", total_size_mb, MAX_CACHE_SIZE_MB)
            files.sort(key=lambda x: x[1])  # oldest first

            for filepath, mtime, size in files:
                os.remove(filepath)
                total_size -= size
                total_size_mb = total_size / (1024 * 1024)
                logger.info("Deleted cached file: %s", os.path.basename(filepath))

                if total_size_mb <= MAX_CACHE_SIZE_MB:
                    break
    except Exception:
        logger.warning("Failed to cleanup cache.")


# ---------------------------------------------------------------------------
# NCBI helpers
# ---------------------------------------------------------------------------


def ncbi_params(**kwargs) -> Dict[str, str]:
    """Attach the NCBI API key + polite tool/email identifiers to every call."""
    params = dict(kwargs)
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    params.setdefault("tool", "verih")
    params.setdefault("email", "verih@example.com")
    return params


def extract_pmid(ids: Dict) -> Optional[str]:
    """Pull a bare PMID out of OpenAlex's `ids.pmid` URL form."""
    raw = ids.get("pmid")
    if not raw:
        return None
    return raw.rstrip("/").split("/")[-1].strip() or None


def extract_pmcid(ids: Dict) -> Optional[str]:
    """Pull a normalised PMCID (e.g. 'PMC1234567') out of OpenAlex's `ids.pmcid`."""
    raw = ids.get("pmcid")
    if not raw:
        return None
    pmcid = raw.rstrip("/").split("/")[-1].strip()
    if not pmcid:
        return None
    if not pmcid.upper().startswith("PMC"):
        pmcid = "PMC" + pmcid
    return pmcid


def reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """
    OpenAlex returns abstracts as an inverted index ({word: [positions]}).
    Rebuild the plain-text abstract from it (zero extra API calls).
    """
    if not inverted_index:
        return ""
    positions: List[tuple] = []
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort(key=lambda x: x[0])
    return " ".join(word for _, word in positions).strip()


def fetch_pmc_sections(pmcid: str) -> Optional[str]:
    """
    Fetch clean full text from the PMC BioC service and keep only the
    abstract + conclusion (falling back to discussion if no explicit
    conclusion section exists). Returns None if the article is not in the
    PMC Open Access subset or has no usable sections.
    """
    pmc_num = pmcid.upper().replace("PMC", "")
    url = f"{BIOC_API}/PMC{pmc_num}/unicode"
    try:
        resp = http.get(url, params=ncbi_params(), timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        logger.info("PMC BioC unavailable for %s.", pmcid)
        return None

    abstract_parts: List[str] = []
    conclusion_parts: List[str] = []
    discussion_parts: List[str] = []

    collections = data if isinstance(data, list) else [data]
    for collection in collections:
        if not isinstance(collection, dict):
            continue
        for document in collection.get("documents", []) or []:
            for passage in document.get("passages", []) or []:
                infons = passage.get("infons", {}) or {}
                section = str(infons.get("section_type", "")).upper()
                text = (passage.get("text") or "").strip()
                if not text:
                    continue
                if section in ABSTRACT_SECTIONS:
                    abstract_parts.append(text)
                elif section in CONCLUSION_SECTIONS:
                    conclusion_parts.append(text)
                elif section in DISCUSSION_SECTIONS:
                    discussion_parts.append(text)

    tail = conclusion_parts if conclusion_parts else discussion_parts
    chosen = abstract_parts + tail
    combined = "\n\n".join(chosen).strip()
    return combined or None


def fetch_pdf_text(pdf_url: str, cache_key: str, title: str) -> Optional[str]:
    """
    Download a PDF (or reuse a cached copy) and extract its text. This is the
    fallback path for papers not available via PMC; publisher PDFs are the ones
    most likely to bot-wall or fail, so failures are expected and swallowed.
    """
    pdf_path = os.path.join(CACHE_DIR, f"{cache_key}.pdf")

    if not os.path.exists(pdf_path):
        logger.info("Downloading PDF: %s", title)
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
            pdf_response = requests.get(pdf_url, timeout=30, headers=headers)
            pdf_response.raise_for_status()

            content_type = pdf_response.headers.get("content-type", "").lower()
            if "application/pdf" not in content_type and not pdf_url.lower().endswith(".pdf"):
                logger.info("URL did not return PDF content-type (%s): %s — skipping.", content_type, title)
                return None

            if len(pdf_response.content) < 1000:
                logger.info("Downloaded content too small for: %s — skipping.", title)
                return None

            with open(pdf_path, "wb") as f:
                f.write(pdf_response.content)
        except Exception as e:
            logger.info("Could not download PDF for: %s — error: %s — skipping.", title, str(e))
            return None
    else:
        logger.info("Using cached PDF: %s", title)

    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
    except Exception:
        logger.info("Could not parse PDF: %s — skipping.", title)
        return None

    return "\n\n".join(p.page_content for p in pages).strip() or None


def fetch_pubmed_abstracts(pmids: List[str]) -> Dict[str, str]:
    """
    Batch-fetch abstracts for many PMIDs in a single EFetch call. This is cheap
    and near-universally available, so it forms the 'floor' for any paper whose
    full text could not be downloaded.
    """
    if not pmids:
        return {}
    try:
        params = ncbi_params(
            db="pubmed",
            id=",".join(pmids),
            rettype="abstract",
            retmode="xml",
        )
        resp = http.get(f"{EUTILS}/efetch.fcgi", params=params, timeout=20)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception:
        logger.info("PubMed EFetch failed for %d PMIDs.", len(pmids))
        return {}

    result: Dict[str, str] = {}
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()

        parts: List[str] = []
        for ab in article.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            txt = "".join(ab.itertext()).strip()
            if not txt:
                continue
            parts.append(f"{label}: {txt}" if label else txt)

        if parts:
            result[pmid] = "\n".join(parts)
    return result


# ---------------------------------------------------------------------------
# Discovery + per-paper resolution
# ---------------------------------------------------------------------------


def sanitize_openalex_search(query: str) -> str:
    """
    OpenAlex treats '?' and '*' as wildcards in the default stemmed search.
    User questions often end with '?', which triggers a 400 unless search.exact
    is used. Strip wildcards so plain-language health questions work as-is.
    """
    cleaned = query.replace("?", " ").replace("*", " ")
    return " ".join(cleaned.split())


def openalex_discovery(query: str) -> List[Dict]:
    """
    Search OpenAlex for relevant candidate papers and read their external IDs
    (pmid / pmcid) directly off each work — no fragile title matching needed.

    A light recency filter is applied, but we deliberately avoid hard citation
    cutoffs so we don't starve the downstream full-text/abstract fetchers.
    """
    search_text = sanitize_openalex_search(query)
    if not search_text:
        logger.warning("OpenAlex search text empty after sanitizing query: %s", query)
        return []

    params = {
        "search": search_text,
        "per_page": 30,  # over-fetch, then keep the first NUM_CANDIDATES usable ones
        "filter": "has_fulltext:true,publication_year:>2009",
        "select": "id,title,publication_year,ids,best_oa_location,open_access,abstract_inverted_index",
    }
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY

    resp = http.get(OPENALEX_API, params=params, timeout=10)
    if not resp.ok:
        detail = resp.text[:500]
        logger.error("OpenAlex discovery failed (%s): %s", resp.status_code, detail)
        resp.raise_for_status()
    works = resp.json().get("results", [])

    candidates: List[Dict] = []
    for work in works:
        ids = work.get("ids", {}) or {}
        pmid = extract_pmid(ids)
        pmcid = extract_pmcid(ids)
        pdf_url = (work.get("best_oa_location") or {}).get("pdf_url")
        inverted_index = work.get("abstract_inverted_index")

        # Skip works we have no way to retrieve anything from.
        if not (pmid or pmcid or pdf_url or inverted_index):
            continue

        candidates.append(
            {
                "idx": len(candidates),
                "title": work.get("title") or "Unknown",
                "year": work.get("publication_year"),
                "pmid": pmid,
                "pmcid": pmcid,
                "pdf_url": pdf_url,
                "inverted_index": inverted_index,
            }
        )
        if len(candidates) >= NUM_CANDIDATES:
            break

    logger.info("OpenAlex discovery: %d usable candidates for query: %s", len(candidates), query)
    return candidates


def fetch_fulltext(candidate: Dict) -> Optional[Dict[str, str]]:
    """
    Full-text retrieval ladder for one candidate (richest first):
      1. PMC BioC full text (abstract + conclusion)  -> source "PMC"
      2. OpenAlex publisher PDF                        -> source "OpenAlex"
    Returns {"text", "source"} or None (abstract floor handled by caller).
    """
    if candidate["pmcid"]:
        text = fetch_pmc_sections(candidate["pmcid"])
        if text:
            return {"text": text, "source": "PMC"}

    if candidate["pdf_url"]:
        cache_key = candidate["pmcid"] or candidate["pmid"] or f"idx{candidate['idx']}"
        text = fetch_pdf_text(candidate["pdf_url"], cache_key, candidate["title"])
        if text:
            return {"text": text, "source": "OpenAlex"}

    return None


def fetch_and_chunk_papers(query: str) -> tuple[List, List[str]]:
    """
    1. Discover candidate papers on OpenAlex.
    2. Concurrently fetch full text (PMC -> OpenAlex PDF) up to a cap / time budget.
    3. Fall back to abstracts (PubMed EFetch, then OpenAlex inverted index) for the rest.
    4. Chunk + tag everything with paper_title / source / year metadata.

    Returns (chunks, paper_titles).
    """
    candidates = openalex_discovery(query)
    if not candidates:
        logger.warning("No usable candidates found for query: %s", query)
        return [], []

    # --- Phase 1: concurrent full-text fetch (bounded by count + wall clock) ---
    fulltext: Dict[int, Dict[str, str]] = {}
    ft_candidates = [c for c in candidates if c["pmcid"] or c["pdf_url"]]
    deadline = time.monotonic() + FETCH_TIME_BUDGET_S

    if ft_candidates:
        executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENCY)
        future_map = {executor.submit(fetch_fulltext, c): c for c in ft_candidates}
        try:
            for future in as_completed(future_map, timeout=FETCH_TIME_BUDGET_S):
                candidate = future_map[future]
                try:
                    result = future.result()
                except Exception:
                    result = None
                if result:
                    fulltext[candidate["idx"]] = result
                if len(fulltext) >= MAX_FULLTEXT_PAPERS or time.monotonic() > deadline:
                    break
        except FuturesTimeoutError:
            logger.warning("Full-text fetch time budget (%ds) exceeded.", FETCH_TIME_BUDGET_S)
        finally:
            # Return promptly: cancel queued work, let in-flight requests die on
            # their own timeouts rather than blocking the response.
            executor.shutdown(wait=False, cancel_futures=True)

    logger.info("Fetched full text for %d/%d candidates.", len(fulltext), len(candidates))

    # --- Phase 2: abstract floor for everything without full text ---
    remaining = [c for c in candidates if c["idx"] not in fulltext]
    pmid_lookup = {c["pmid"]: c for c in remaining if c["pmid"]}
    abstracts = fetch_pubmed_abstracts(list(pmid_lookup.keys())) if pmid_lookup else {}

    # --- Phase 3: chunk + tag ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List = []
    paper_titles: List[str] = []

    def add_paper(title: str, year, text: str, source: str, filter_noise: bool) -> None:
        docs = splitter.create_documents([text])
        kept = 0
        for doc in docs:
            if filter_noise and not is_useful_chunk(doc.page_content):
                continue
            doc.metadata["paper_title"] = title
            doc.metadata["source"] = source
            if year:
                doc.metadata["year"] = year
            all_chunks.append(doc)
            kept += 1
        if kept:
            paper_titles.append(title)
            logger.info("Paper '%s' [%s]: %d chunks kept.", title, source, kept)

    # Full-text papers (PDF text is noisy → filter; PMC text is clean → keep).
    for candidate in candidates:
        if candidate["idx"] in fulltext:
            result = fulltext[candidate["idx"]]
            add_paper(
                candidate["title"],
                candidate["year"],
                result["text"],
                result["source"],
                filter_noise=(result["source"] == "OpenAlex"),
            )

    # Abstract floor (PubMed first, then OpenAlex's reconstructed abstract).
    for candidate in remaining:
        text: Optional[str] = None
        source: Optional[str] = None
        if candidate["pmid"] and candidate["pmid"] in abstracts:
            text = abstracts[candidate["pmid"]]
            source = "PubMed Abstract"
        elif candidate["inverted_index"]:
            text = reconstruct_abstract(candidate["inverted_index"])
            source = "OpenAlex Abstract"

        if text and len(text.strip()) >= 40:
            add_paper(candidate["title"], candidate["year"], text, source, filter_noise=False)

    cleanup_cache()
    return all_chunks, paper_titles


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------


def build_answer(question: str, chunks: List) -> AnswerResponse:
    """
    1. Embed all chunks into an in-memory Chroma store.
    2. Over-retrieve, then cap chunks-per-paper so the answer draws on MULTIPLE
       studies rather than a single one (source diversity).
    3. Feed the selected chunks + question into Gemini.
    4. Return the answer plus the source paper titles actually used.
    """
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)

    # Over-retrieve so we have room to enforce per-paper diversity.
    fetch_k = min(12, len(chunks))
    candidate_docs = vectorstore.similarity_search(question, k=fetch_k)

    if not candidate_docs:
        return AnswerResponse(
            answer="The research papers do not provide a clear answer to this question.",
            sources=[],
        )

    # Cap chunks per paper, then take the top diverse set.
    selected: List = []
    per_paper: Dict[str, int] = {}
    for doc in candidate_docs:
        title = doc.metadata.get("paper_title", "Unknown paper")
        if per_paper.get(title, 0) >= MAX_CHUNKS_PER_PAPER:
            continue
        per_paper[title] = per_paper.get(title, 0) + 1
        selected.append(doc)
        if len(selected) >= ANSWER_CHUNKS:
            break

    context_text = "\n\n".join(doc.page_content for doc in selected)

    # Cite the papers that actually grounded the answer (deduped, with year).
    sources: List[str] = []
    seen = set()
    for doc in selected:
        title = doc.metadata.get("paper_title", "Unknown paper")
        year = doc.metadata.get("year")
        label = f"{title} ({year})" if year else title
        if label not in seen:
            seen.add(label)
            sources.append(label)

    prompt = ANSWER_PROMPT.format(context=context_text, question=question)
    response = llm.invoke(prompt)

    return AnswerResponse(answer=response.content, sources=sources)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    """Liveness probe — useful for Docker / cloud health checks."""
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    """
    Main endpoint.

    Accepts a plain health question in JSON, e.g.:
        { "question": "Is raw milk good?" }

    Returns:
        { "answer": "...", "sources": ["Paper Title 1 (2021)", ...] }
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    logger.info("Received question: %s", question)

    try:
        chunks, _ = fetch_and_chunk_papers(question)
    except Exception:
        logger.exception("Failed to fetch papers.")
        raise HTTPException(status_code=502, detail="Failed to fetch research papers.")

    if not chunks:
        return AnswerResponse(
            answer="No relevant research papers could be retrieved for this question.",
            sources=[],
        )

    try:
        result = build_answer(question, chunks)
    except Exception:
        logger.exception("Failed to generate answer.")
        raise HTTPException(status_code=500, detail="Failed to generate answer.")

    logger.info("Answer: %s | Sources: %s", result.answer, result.sources)
    return result


# ---------------------------------------------------------------------------
# Dev server entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
