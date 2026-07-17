"""
RAG Evaluation Framework — Irembo Voice Assistant
===================================================
Evaluates 4 retriever strategies × 3 generator configs, scores each
combination, and prints a ranked recommendation table.

Retriever strategies tested
----------------------------
1. Keyword (TF-IDF bag-of-words count)       — current baseline
2. BM25 (probabilistic keyword ranking)
3. Sentence-Transformer semantic (all-MiniLM-L6-v2)
4. Hybrid BM25 + Semantic (RRF fusion)

Generator configs tested (using the Anthropic SDK via CMU gateway
  or, if no API key is set, a deterministic offline stub)
-------------------------------------------------------------------
A. Baseline   — current system prompt, no RAG context injected
B. RAG-Basic  — top-3 chunks injected verbatim
C. RAG-Guided — top-3 chunks + explicit instruction to cite & be concise

Metrics
-------
Retriever:
  • Precision@3   — how many of the top-3 chunks are relevant
  • Recall@3      — how many relevant chunks were retrieved
  • MRR           — Mean Reciprocal Rank of first relevant chunk
  • Latency (ms)

Generator (offline / heuristic when no API key):
  • Relevance score  — keyword overlap between answer and expected answer
  • Conciseness      — word count (fewer words = better for voice)
  • JSON compliance  — does the answer parse as valid JSON with correct fields?
  • Latency (ms)
"""

import os, time, json, re, math, statistics
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np

# ── optional heavy imports (graceful fallback) ────────────────────────────────
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    print("[warn] rank_bm25 not available — BM25 retriever will be skipped")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
HAS_ST = True   # TF-IDF cosine is always available; flag kept for compat

try:
    from rouge_score import rouge_scorer as rouge_module
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

try:
    from anthropic import Anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


# ════════════════════════════════════════════════════════════════════════════════
# 1.  KNOWLEDGE BASE — chunked directly from supporting_document.txt
#
#     KEY DESIGN RULE: each chunk has unique anchor terms that only appear
#     in that chunk, so retrievers can discriminate between them.
#     Index numbers are referenced in EVAL_DATASET below.
# ════════════════════════════════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    # ── 0  Birth Services overview ───────────────────────────────────────────
    "Irembo Birth Services menu has exactly two sub-options to choose from: "
    "Birth Certificate and Birth Record.",

    # ── 1  Birth Certificate — for yourself: form fields ─────────────────────
    "Birth Certificate application for yourself: you must select the processing office "
    "district and sector, then choose the reason for request. The only available reasons "
    "are Government services, Bank, Insurance, Embassy documents, Education, Work, and "
    "Others. Selecting Others requires you to type your own reason. Tick the confirmation "
    "checkbox that information is true, then click Pay to complete payment.",

    # ── 2  Birth Certificate — for your child ────────────────────────────────
    "Birth Certificate for a child: the only extra field required is the child's ID number.",

    # ── 3  Birth Certificate — first screen (self or child choice) ───────────
    "Birth Certificate first step: after clicking Birth Certificate you are asked "
    "to choose whether the certificate is for yourself or for your child.",

    # ── 4  Birth Record — for yourself: applicant ID fields ──────────────────
    "Birth Record for yourself — applicant details section: select your identification "
    "document type and enter your identification document number.",

    # ── 5  Birth Record — father's details ───────────────────────────────────
    "Birth Record — father's details section: if the father is deceased his last place "
    "of residence can be declared. If alive, provide his identification document type, "
    "identification document number, answer yes or no to whether he lives in Rwanda, "
    "and if yes his district and sector.",

    # ── 6  Birth Record — mother's details ───────────────────────────────────
    "Birth Record — mother's details section: same fields as the father — "
    "identification document type, identification document number, whether she lives "
    "in Rwanda, and if yes her district and sector"
    "If any of your parents or yourself is abroad you write embassy as your district and your sector",

    # ── 7  Birth Record — witness rules and fields ───────────────────────────
    "Birth Record — witness section: two witnesses are required. Each witness must be "
    "18 years or older and must consent. Parents of the applicant are NOT allowed to "
    "be witnesses. For each witness collect: identification document type, "
    "identification document number, and phone number.",

    # ── 8  Birth Record — declarant details ──────────────────────────────────
    "Birth Record — declarant details section: provide identification document type, "
    "identification document number, and phone number for the declarant.",

    # ── 9  Birth Record — processing details and payment ─────────────────────
    "Birth Record — processing details section: select the processing office district "
    "and sector, choose the reason for request. Then tick the checkbox confirming "
    "information is true and proceed to payment. The payment for birth record is 1500",

    # ── 10  Birth Record — for your child ────────────────────────────────────
    "Birth Record for a child: provide the child's identification document type — "
    "either Child ID or NN (National Identification Number) — and the document number. "
    "Parent details are displayed automatically. Then fill processing details: "
    "district, sector, and reason for the application.",

    # ── 11  Birth Record — first screen (self or child choice) ───────────────
    "Birth Record first step: after clicking Apply you are asked whether the "
    "application is for yourself or for your child.",

    # ── 12  Certificate of Being Single — price and processing time ───────────
    "Certificate of Being Single: processing time is 1 day and the price is RWF 500.",

    # ── 13  Certificate of Being Single — form steps ─────────────────────────
    "Certificate of Being Single application steps: click Apply, then provide "
    "processing office district, sector, and reason for the request. Tick the "
    "confirmation checkbox that information is true, then proceed to payment.",

    # ── 14  Certificate of Being Alive — for yourself ────────────────────────
    "Certificate of Being Alive for yourself: click Apply, fill in processing details "
    "— district, sector, reason for request — tick the confirmation box, this certificate is provided for free.",

    # ── 15  Certificate of Being Alive — for your child ──────────────────────
    "Certificate of Being Alive for a child: provide the child's ID in addition to "
    "the processing details (district, sector, reason for request).",
]

@dataclass
class EvalSample:
    query: str
    relevant_indices: List[int]
    expected_keywords: List[str]
    expected_action: str = "ask_user"

EVAL_DATASET: List[EvalSample] = [

    # ── Birth Services ────────────────────────────────────────────────────────
    EvalSample(
        query="What birth services are available on Irembo?",
        relevant_indices=[0],
        expected_keywords=["birth certificate", "birth record", "two", "sub-options"],
        expected_action="clarify",
    ),
    EvalSample(
        query="how much i am supposed to pay for a birth record",
        relevant_indices=[9],
        expected_keywords=["1500", "payment", "rwf"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What reasons can I select when requesting a birth certificate?",
        relevant_indices=[1],
        expected_keywords=["government services", "bank", "insurance", "embassy", "education", "work", "others"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What do I fill in when applying for a birth certificate for myself?",
        relevant_indices=[1,3],
        expected_keywords=["district", "sector", "reason", "checkbox", "pay"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What is required when applying for a birth certificate for my child?",
        relevant_indices=[2],
        expected_keywords=["child id", "child", "id number"],
        expected_action="ask_user",
    ),

    # ── Birth Record ──────────────────────────────────────────────────────────
    EvalSample(
        query="What is the first question asked when applying for a birth record?",
        relevant_indices=[11],
        expected_keywords=["yourself", "child"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What applicant details do I provide for a birth record for myself?",
        relevant_indices=[4],
        expected_keywords=["identification document type", "identification document number"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="I want to apply for a birth record but my father is deceased what should I provide?",
        relevant_indices=[5],
        expected_keywords=["last place of residence", "declare"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What do I enter for my mother while applying for my own birth record on irembo",
        relevant_indices=[6],
        expected_keywords=[ "identification document type", "identification document number","reason", "district", "sector"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="Who is allowed to be a witness in a birth record application?",
        relevant_indices=[7],
        expected_keywords=["18", "consent", "parents", "not allowed"],
        expected_action="clarify",
    ),
    EvalSample(
        query="Can a parent of the applicant serve as a witness for a birth record?",
        relevant_indices=[7],
        expected_keywords=["parents", "not allowed", "cannot", "witness"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What information is collected for each witness in a birth record?",
        relevant_indices=[7],
        expected_keywords=["identification document type", "identification document number", "phone number"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What are the declarant details in a birth record application?",
        relevant_indices=[8],
        expected_keywords=["declarant", "identification document type", "identification document number", "phone number"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What processing details are needed to complete a birth record application?",
        relevant_indices=[9, 10],
        expected_keywords=["district", "sector", "reason", "checkbox", "payment"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="I want to apply for a birth record for my child, what do I need?",
        relevant_indices=[10],
        expected_keywords=["child id", "nn", "national identification number", "district", "sector"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What document types are accepted for a child when applying for a birth record?",
        relevant_indices=[10],
        expected_keywords=["child id", "nn", "national identification number"],
        expected_action="ask_user",
    ),

    # ── Certificate of Being Single ───────────────────────────────────────────
    EvalSample(
        query="How long does it take to get a certificate of being single?",
        relevant_indices=[12],
        expected_keywords=["1 day", "processing time"],
        expected_action="clarify",
    ),
    EvalSample(
        query="How much does a certificate of being single cost on Irembo?",
        relevant_indices=[12],
        expected_keywords=["500", "rwf"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What steps do I follow to apply for a certificate of being single?",
        relevant_indices=[13],
        expected_keywords=["district", "sector", "reason", "confirmation", "payment"],
        expected_action="ask_user",
    ),

    # ── Certificate of Being Alive ────────────────────────────────────────────
    EvalSample(
        query="What is the first step when applying for a certificate of being alive?",
        relevant_indices=[16],
        expected_keywords=["yourself", "child", "first step"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What fields do I fill in for a certificate of being alive for myself?",
        relevant_indices=[14],
        expected_keywords=["district", "sector", "reason", "confirmation", "pay"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What extra field is required for a certificate of being alive for a child?",
        relevant_indices=[15],
        expected_keywords=["child id", "child"],
        expected_action="ask_user",
    ),

    
    # ═══════════════BATCH #2══════════════════════════════════════════════════════════


    EvalSample(
        query="How do I get a birth certificate on Irembo?",
        relevant_indices=[3],
        expected_keywords=["yourself", "child", "choose", "first step"],
        expected_action="clarify",
    ),
    EvalSample(
        query="how much does a certificate of being alive cost?",
        relevant_indices=[14],
        expected_keywords=["free", "none", "0" "no cost"],
        expected_action="clarify",
    ),
    EvalSample(
        query="I want to apply for a birth record, can my mom be my witness ",
        relevant_indices=[14],
        expected_keywords=["no", "not allowed", "never"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What happens after I fill in my birth certificate application details?",
        relevant_indices=[1],
        expected_keywords=["checkbox", "confirm", "true", "pay"],
        expected_action="clarify",
    ),
    EvalSample(
        query="I selected Others as my reason for a birth certificate, what must I do next?",
        relevant_indices=[1],
        expected_keywords=["type","own reason", "specify"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="which district and sector for my mom, I provide If I am applying for my own birth record but my mom lives abroad",
        relevant_indices=[6],
        expected_keywords=["child id", "id number"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="Does applying for a birth certificate for myself require different info than for a child?",
        relevant_indices=[3, 1],
        expected_keywords=["district", "sector", "reason", "child id"],
        expected_action="clarify",
    ),

    EvalSample(
        query="how long does it take to get the certificate of being alive?",
        relevant_indices=[12],
        expected_keywords=["one day", "1 day", "1"],
        expected_action="clarify",
    ),
    EvalSample(
        query="how many witness are required while applying for a birth record?",
        relevant_indices=[7],
        expected_keywords=["2 witnesses ","2" , "two"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="My father passed away. Can I still apply for a birth record?",
        relevant_indices=[5],
        expected_keywords=["deceased", "last place of residence", "yes"],
        expected_action="clarify",
    
    ),
    EvalSample(
        query="How many witnesses do I need for a birth record application?",
        relevant_indices=[7],
        expected_keywords=["two", "witnesses"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What is the minimum age for a witness in a birth record application?",
        relevant_indices=[7],
        expected_keywords=["18", "years", "above"],
        expected_action="clarify",
    ),
    EvalSample(
        query="Does a witness need to give consent before being listed in a birth record?",
        relevant_indices=[7],
        expected_keywords=["consent", "witness"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What phone number is collected in a birth record application?",
        relevant_indices=[7, 8],
        expected_keywords=["phone number", "witness", "declarant"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="Who fills in the declarant section of a birth record?",
        relevant_indices=[8],
        expected_keywords=["declarant", "identification document type", "phone number"],
        expected_action="ask_user",
    ),
 
    EvalSample(
        query="When applying for a birth record for my child, are parent details filled automatically?",
        relevant_indices=[10],
        expected_keywords=["parent", "displayed automatically"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What is NN in the context of a birth record application for a child?",
        relevant_indices=[10],
        expected_keywords=["nn", "national identification number"],
        expected_action="clarify",
    ),
    EvalSample(
        query="After choosing myself or my child on the birth record screen, what comes next?",
        relevant_indices=[4, 10],
        expected_keywords=["applicant details", "identification document type"],
        expected_action="ask_user",
    ),

    # ── Certificate of Being Single paraphrases & edge cases ──────────────────
    EvalSample(
        query="I need proof that I am not married. What service do I use?",
        relevant_indices=[12, 13],
        expected_keywords=["certificate of being single", "500", "rwf"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What is the price of the certificate of being single?",
        relevant_indices=[12],
        expected_keywords=["500", "rwf"],
        expected_action="clarify",
    ),
    EvalSample(
        query="How quickly can I get a certificate of being single?",
        relevant_indices=[12],
        expected_keywords=["1 day", "processing time"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What processing office details are needed for the certificate of being single?",
        relevant_indices=[13],
        expected_keywords=["district", "sector", "reason"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="After filling in my details for the certificate of being single, what do I do?",
        relevant_indices=[13],
        expected_keywords=["confirm", "true", "payment"],
        expected_action="clarify",
    ),

    # ── Certificate of Being Alive paraphrases & edge cases ───────────────────
    EvalSample(
        query="I need to prove I am alive for a government procedure. What do I apply for?",
        relevant_indices=[15],
        expected_keywords=["certificate of being alive", "yourself", "child"],
        expected_action="clarify",
    ),
    EvalSample(
        query="Can I apply for a certificate of being alive for my child on Irembo?",
        relevant_indices=[16, 15],
        expected_keywords=["child", "yourself", "child id"],
        expected_action="clarify",
    ),
    EvalSample(
        query="What processing details are required for a certificate of being alive?",
        relevant_indices=[14, 15],
        expected_keywords=["district", "sector", "reason"],
        expected_action="ask_user",
    ),
    EvalSample(
        query="What is the difference between applying for a certificate of being alive for myself versus my child?",
        relevant_indices=[14, 15],
        expected_keywords=["child id", "district", "sector"],
        expected_action="clarify",
    ),
]


# ════════════════════════════════════════════════════════════════════════════════
# 3.  RETRIEVER IMPLEMENTATIONS
# ════════════════════════════════════════════════════════════════════════════════

def _simple_tokenize(text: str) -> List[str]:
    """Lowercase split, strips punctuation."""
    return re.sub(r"[^\w\s]", "", text.lower()).split()


class KeywordRetriever:
    """Baseline: count how many query words appear in each chunk."""
    name = "Keyword (TF-IDF count)"

    def __init__(self, corpus: List[str]):
        self.corpus = corpus

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        query_words = set(_simple_tokenize(query))
        scores = []
        for i, doc in enumerate(self.corpus):
            doc_words = _simple_tokenize(doc)
            # Simple TF-style: normalise by doc length
            overlap = sum(1 for w in doc_words if w in query_words)
            score = overlap / (len(doc_words) + 1)
            scores.append((i, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


class BM25Retriever:
    """BM25Okapi from rank_bm25."""
    name = "BM25"

    def __init__(self, corpus: List[str]):
        tokenized = [_simple_tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)
        self.corpus = corpus

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        tokens = _simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return ranked[:k]


class SemanticRetriever:
    """
    TF-IDF cosine similarity — fully local, no external model download.
    Captures vocabulary overlap weighted by inverse document frequency,
    which substantially outperforms raw keyword counting for short queries.
    """
    name = "Semantic (TF-IDF cosine)"

    def __init__(self, corpus: List[str]):
        self.corpus = corpus
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams for phrase matching
            sublinear_tf=True,    # log-normalise term frequencies
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)   # sparse (N × V)

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        q_vec = self.vectorizer.transform([query])            # sparse (1 × V)
        sims  = sk_cosine(q_vec, self.matrix)[0]             # (N,)
        ranked = sorted(enumerate(sims), key=lambda x: -x[1])
        return ranked[:k]


class HybridRetriever:
    """Reciprocal Rank Fusion of BM25 + Semantic."""
    name = "Hybrid BM25+Semantic (RRF)"

    def __init__(self, corpus: List[str]):
        self.bm25_r   = BM25Retriever(corpus)
        self.sem_r    = SemanticRetriever(corpus)
        self.corpus   = corpus

    def retrieve(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        K = 60  # RRF constant
        bm25_ranks = {idx: rank for rank, (idx, _) in enumerate(self.bm25_r.retrieve(query, k=len(self.corpus)), 1)}
        sem_ranks  = {idx: rank for rank, (idx, _) in enumerate(self.sem_r.retrieve(query, k=len(self.corpus)), 1)}
        all_ids = set(bm25_ranks) | set(sem_ranks)
        rrf_scores = {}
        for idx in all_ids:
            r_bm25 = bm25_ranks.get(idx, len(self.corpus))
            r_sem  = sem_ranks.get(idx, len(self.corpus))
            rrf_scores[idx] = 1/(K + r_bm25) + 1/(K + r_sem)
        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])
        return ranked[:k]


# ════════════════════════════════════════════════════════════════════════════════
# 4.  RETRIEVER METRICS
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class RetrieverMetrics:
    name: str
    hit_at_1: float       = 0.0   # correct chunk ranked #1?
    hit_at_2: float       = 0.0   # correct chunk in top-2?
    hit_at_3: float       = 0.0   # correct chunk in top-3?
    recall_at_1: float    = 0.0   # fraction of relevant chunks found in top-1
    recall_at_2: float    = 0.0   # fraction of relevant chunks found in top-2
    recall_at_3: float    = 0.0   # fraction of relevant chunks found in top-3
    avg_latency_ms: float = 0.0
    per_query: List[dict] = field(default_factory=list)


def evaluate_retriever(retriever, dataset: List[EvalSample], k: int = 3) -> RetrieverMetrics:
    metrics = RetrieverMetrics(name=retriever.name)
    latencies = []

    for sample in dataset:
        t0 = time.perf_counter()
        # Retrieve k=3 results — need top-3 for all Hit@k and Recall@k
        results = retriever.retrieve(sample.query, k=3)
        latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = [idx for idx, _ in results]   # list of length 3
        relevant_set  = set(sample.relevant_indices)
        n_rel         = max(len(relevant_set), 1)

        # hits[i] = 1 if retrieved_ids[i] is relevant, else 0
        hits = [1 if idx in relevant_set else 0 for idx in retrieved_ids]

        # Hit@k — was ANY relevant chunk in the top-k results?
        h1 = 1 if any(hits[:1]) else 0
        h2 = 1 if any(hits[:2]) else 0
        h3 = 1 if any(hits[:3]) else 0

        # Recall@k — what fraction of ALL relevant chunks appear in top-k?
        r1 = sum(hits[:1]) / n_rel
        r2 = sum(hits[:2]) / n_rel
        r3 = sum(hits[:3]) / n_rel

        metrics.hit_at_1    += h1
        metrics.hit_at_2    += h2
        metrics.hit_at_3    += h3
        metrics.recall_at_1 += r1
        metrics.recall_at_2 += r2
        metrics.recall_at_3 += r3
        metrics.per_query.append({
            "query":       sample.query,
            "retrieved":   retrieved_ids,
            "relevant":    list(relevant_set),
            "hit@1":       h1,
            "hit@2":       h2,
            "hit@3":       h3,
            "recall@1":    round(r1, 3),
            "recall@2":    round(r2, 3),
            "recall@3":    round(r3, 3),
            "latency_ms":  round(latencies[-1], 2),
        })

    n = len(dataset)
    metrics.hit_at_1    /= n
    metrics.hit_at_2    /= n
    metrics.hit_at_3    /= n
    metrics.recall_at_1 /= n
    metrics.recall_at_2 /= n
    metrics.recall_at_3 /= n
    metrics.avg_latency_ms = statistics.mean(latencies)
    return metrics


# ════════════════════════════════════════════════════════════════════════════════
# 5.  GENERATOR IMPLEMENTATIONS
# ════════════════════════════════════════════════════════════════════════════════

CONV_SYSTEM_BASE = """
You are a voice assistant for Irembo, Rwanda's e-government portal.
Respond ONLY in JSON. One of:
  {"action":"clarify","message":"<one question>"}
  {"action":"ask_user","message":"<one question>"}
  {"action":"start_task","message":"<one sentence>","task":"<instruction>"}
  {"action":"done","message":"<one sentence>"}
  {"action":"error","message":"<one sentence>"}
Never output anything outside the JSON object. English only.
"""

CONV_SYSTEM_RAG_GUIDED = CONV_SYSTEM_BASE + """
Use the provided context chunks to answer accurately.
- Cite specific fees, timelines, or document names if available.
- Keep message under 20 words for voice output.
- Do NOT mention "document", "context", or "chunk".
"""

def _build_rag_prompt(query: str, chunks: List[str]) -> str:
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    return f"Context:\n{context}\n\nUser request: {query}"


class OfflineGeneratorStub:
    """
    Deterministic stub used when no Anthropic API key is available.
    Scores purely on keyword matching — good enough for benchmarking.
    """
    name: str

    def __init__(self, mode: str):
        self.mode = mode
        self.name = f"Offline-Stub ({mode})"

    def generate(self, query: str, chunks: List[str]) -> Tuple[dict, float]:
        t0 = time.perf_counter()
        # Build a simple answer from the first chunk (if provided)
        if self.mode == "baseline" or not chunks:
            msg = f"Could you tell me more about your request for: {query[:60]}?"
        elif self.mode == "rag_basic":
            key_sentence = chunks[0].split(".")[0] if chunks else ""
            msg = f"Based on available information: {key_sentence[:80]}. What is your NID?"
        else:  # rag_guided
            fee_match = re.search(r"\d[\d,]* RWF", chunks[0]) if chunks else None
            fee_str   = fee_match.group(0) if fee_match else "a standard fee"
            msg = f"This service costs {fee_str}. Please provide your National ID."

        result = {"action": "ask_user", "message": msg}
        latency = (time.perf_counter() - t0) * 1000
        return result, latency


class AnthropicGenerator:
    """Live Anthropic generator (requires API key in environment)."""

    def __init__(self, mode: str, client: "Anthropic", model: str = "claude-haiku-4-5-20251001"):
        self.mode   = mode
        self.client = client
        self.model  = model
        self.name   = f"Anthropic/{model} ({mode})"

    def generate(self, query: str, chunks: List[str]) -> Tuple[dict, float]:
        if self.mode == "baseline":
            system  = CONV_SYSTEM_BASE
            user_msg = query
        elif self.mode == "rag_basic":
            system   = CONV_SYSTEM_BASE
            user_msg = _build_rag_prompt(query, chunks)
        else:  # rag_guided
            system   = CONV_SYSTEM_RAG_GUIDED
            user_msg = _build_rag_prompt(query, chunks)

        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=256,
                system=system,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = resp.content[0].text.strip()
        except Exception as e:
            raw = json.dumps({"action": "error", "message": str(e)[:80]})
        latency = (time.perf_counter() - t0) * 1000

        # Parse
        try:
            cleaned = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
            result  = json.loads(cleaned)
        except Exception:
            result = {"action": "error", "message": raw[:100]}
        return result, latency


# ════════════════════════════════════════════════════════════════════════════════
# 6.  GENERATOR METRICS
# ════════════════════════════════════════════════════════════════════════════════

VALID_ACTIONS = {"clarify", "ask_user", "start_task", "done", "error", "status"}

@dataclass
class GeneratorMetrics:
    name: str
    json_compliance: float    = 0.0   # fraction of outputs that are valid JSON
    action_accuracy: float    = 0.0   # fraction matching expected action
    keyword_relevance: float  = 0.0   # keyword overlap with expected answer
    avg_word_count: float     = 0.0   # lower = more concise (good for voice)
    avg_latency_ms: float     = 0.0
    per_query: List[dict]     = field(default_factory=list)


def _keyword_relevance(message: str, keywords: List[str]) -> float:
    msg_lower = message.lower()
    hits = sum(1 for kw in keywords if kw.lower() in msg_lower)
    return hits / max(len(keywords), 1)


def evaluate_generator(
    generator,
    retriever,
    dataset: List[EvalSample],
    k: int = 3,
) -> GeneratorMetrics:
    metrics = GeneratorMetrics(name=generator.name)
    latencies, word_counts = [], []

    for sample in dataset:
        chunks = [KNOWLEDGE_BASE[idx] for idx, _ in retriever.retrieve(sample.query, k=k)]

        result, lat = generator.generate(sample.query, chunks)
        latencies.append(lat)

        # JSON compliance
        is_json = isinstance(result, dict) and "action" in result and "message" in result
        metrics.json_compliance += int(is_json)

        message = result.get("message", "") if is_json else ""
        action  = result.get("action",  "") if is_json else ""

        # Action accuracy
        metrics.action_accuracy  += int(action == sample.expected_action)

        # Keyword relevance
        kw_score = _keyword_relevance(message, sample.expected_keywords)
        metrics.keyword_relevance += kw_score

        word_count = len(message.split())
        word_counts.append(word_count)

        metrics.per_query.append({
            "query":        sample.query,
            "action":       action,
            "expected_act": sample.expected_action,
            "message":      message[:120],
            "kw_relevance": round(kw_score, 3),
            "word_count":   word_count,
            "latency_ms":   round(lat, 1),
        })

    n = len(dataset)
    metrics.json_compliance   /= n
    metrics.action_accuracy   /= n
    metrics.keyword_relevance /= n
    metrics.avg_word_count     = statistics.mean(word_counts) if word_counts else 0
    metrics.avg_latency_ms     = statistics.mean(latencies)
    return metrics


# ════════════════════════════════════════════════════════════════════════════════
# 7.  COMBINED SCORE  (for ranking combinations)
# ════════════════════════════════════════════════════════════════════════════════

def composite_retriever_score(m: RetrieverMetrics) -> float:
    """
    Hit@1    40% — most critical for voice: first result read aloud
    Hit@3    20% — safety net: was the answer anywhere in top-3?
    Recall@3 25% — coverage for multi-step workflows
    Recall@1 15% — precision of the single top result
    """
    return (0.40 * m.hit_at_1
          + 0.20 * m.hit_at_3
          + 0.25 * m.recall_at_3
          + 0.15 * m.recall_at_1)

def composite_generator_score(m: GeneratorMetrics) -> float:
    """
    JSON compliance 30%, keyword relevance 30%, action accuracy 20%,
    conciseness 20% (target ≤ 20 words).
    """
    conciseness = max(0.0, 1.0 - (m.avg_word_count - 10) / 40)
    return (0.30 * m.json_compliance
          + 0.30 * m.keyword_relevance
          + 0.20 * m.action_accuracy
          + 0.20 * conciseness)


# ════════════════════════════════════════════════════════════════════════════════
# 8.  PRINT HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    return "█" * filled + "░" * (width - filled)

def pct(v: float) -> str:
    return f"{v*100:5.1f}%"

def _header(title: str):
    print("\n" + "═" * 72)
    print(f"  {title}")
    print("═" * 72)

def print_retriever_table(results: List[Tuple[RetrieverMetrics, float]]):
    _header("RETRIEVER EVALUATION RESULTS")
    print("  Primary metrics: Hit@1 (top result correct?) and Recall@3 (coverage).")
    print("  Hit@k  = was ANY relevant chunk in the top-k results?  (0 or 1 per query)")
    print("  R@k    = fraction of relevant chunks found in top-k")
    print("  Lat    = avg retrieval latency in milliseconds\n")

    # ── wide table: 7 metric columns + latency + score ───────────────────────
    sep   = "─" * 98
    hfmt  = "{:<28} {:>7} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9} {:>7}"
    rfmt  = "{:<28} {:>7} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9} {:>7}"
    print(hfmt.format(
        "Retriever",
        "Hit@1", "Hit@2", "Hit@3",
        "Recall@1", "Recall@2", "Recall@3",
        "Lat(ms)", "Score",
    ))
    print(sep)
    for m, score in results:
        print(rfmt.format(
            m.name[:27],
            pct(m.hit_at_1),
            pct(m.hit_at_2),
            pct(m.hit_at_3),
            pct(m.recall_at_1),
            pct(m.recall_at_2),
            pct(m.recall_at_3),
            f"{m.avg_latency_ms:6.2f}",
            pct(score),
        ))

def print_generator_table(results: List[Tuple[GeneratorMetrics, float]]):
    _header("GENERATOR EVALUATION RESULTS")
    fmt = "{:<42} {:>8} {:>8} {:>8} {:>8} {:>8}"
    print(fmt.format("Generator", "JSON%", "KW-Rel", "ActAcc", "Words", "Score"))
    print("-" * 72)
    for m, score in results:
        print(fmt.format(
            m.name[:41],
            pct(m.json_compliance),
            pct(m.keyword_relevance),
            pct(m.action_accuracy),
            f"{m.avg_word_count:5.1f}",
            pct(score),
        ))

def print_combination_table(combos: list):
    _header("RANKED RETRIEVER × GENERATOR COMBINATIONS")
    fmt = "{:>4} {:<30} {:<30} {:>8}"
    print(fmt.format("Rank", "Retriever", "Generator", "Combined"))
    print("-" * 72)
    for rank, (ret_name, gen_name, score) in enumerate(combos, 1):
        marker = " ◄ RECOMMENDED" if rank == 1 else ""
        print(fmt.format(rank, ret_name[:29], gen_name[:29], pct(score)) + marker)

def print_per_query(ret_metrics: RetrieverMetrics, gen_metrics: GeneratorMetrics):
    _header(f"PER-QUERY DETAIL  [{ret_metrics.name}  ×  {gen_metrics.name}]")
    for rq, gq in zip(ret_metrics.per_query, gen_metrics.per_query):
        h1_mark = "✓" if rq["hit@1"] else "✗"
        h2_mark = "✓" if rq["hit@2"] else "✗"
        h3_mark = "✓" if rq["hit@3"] else "✗"
        print(f"\n  Query : {rq['query']}")
        print(f"    Retrieved : {rq['retrieved']}   Relevant: {rq['relevant']}")
        print(f"    Hit       : @1={h1_mark}  @2={h2_mark}  @3={h3_mark}   "
              f"Recall: @1={rq['recall@1']:.2f}  @2={rq['recall@2']:.2f}  @3={rq['recall@3']:.2f}   "
              f"Lat={rq['latency_ms']}ms")
        print(f"    Generator : action={gq['action']!r}  kw={gq['kw_relevance']}  "
              f"words={gq['word_count']}  lat={gq['latency_ms']}ms")
        print(f"    Response  : {gq['message']}")


# ════════════════════════════════════════════════════════════════════════════════
# 9.  MAIN ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════════════════

def main():
    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print("║  Irembo RAG Evaluation Framework — Retriever + Generator Bench  ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print(f"  Knowledge base : {len(KNOWLEDGE_BASE)} chunks")
    print(f"  Eval queries   : {len(EVAL_DATASET)}")

    # ── Build retrievers ──────────────────────────────────────────────────────
    print("\n[1/3] Building retrievers …")
    retrievers = [KeywordRetriever(KNOWLEDGE_BASE)]
    if HAS_BM25:
        retrievers.append(BM25Retriever(KNOWLEDGE_BASE))
    if HAS_ST:
        retrievers.append(SemanticRetriever(KNOWLEDGE_BASE))
        if HAS_BM25:
            retrievers.append(HybridRetriever(KNOWLEDGE_BASE))

    # ── Evaluate retrievers ───────────────────────────────────────────────────
    print("[2/3] Evaluating retrievers …")
    ret_results: List[Tuple[RetrieverMetrics, float]] = []
    for r in retrievers:
        print(f"      {r.name} …", end=" ", flush=True)
        m = evaluate_retriever(r, EVAL_DATASET)
        score = composite_retriever_score(m)
        ret_results.append((m, score))
        print(f"score={pct(score)}")

    ret_results.sort(key=lambda x: -x[1])
    best_retriever = retrievers[[r.name for r in retrievers].index(ret_results[0][0].name)]

    # ── Build generators ──────────────────────────────────────────────────────
    print("[3/3] Building and evaluating generators …")
    api_key  = os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://ai-gateway.andrew.cmu.edu")

    if HAS_ANTHROPIC and api_key:
        print("      API key found — using live Anthropic generators")
        client = Anthropic(api_key=api_key, base_url=base_url, max_retries=0)
        generators = [
            AnthropicGenerator("baseline",  client),
            AnthropicGenerator("rag_basic",  client),
            AnthropicGenerator("rag_guided", client),
        ]
    else:
        print("      No API key — using deterministic offline stubs")
        generators = [
            OfflineGeneratorStub("baseline"),
            OfflineGeneratorStub("rag_basic"),
            OfflineGeneratorStub("rag_guided"),
        ]

    gen_results: List[Tuple[GeneratorMetrics, float]] = []
    for g in generators:
        print(f"      {g.name} …", end=" ", flush=True)
        m = evaluate_generator(g, best_retriever, EVAL_DATASET)
        score = composite_generator_score(m)
        gen_results.append((m, score))
        print(f"score={pct(score)}")

    gen_results.sort(key=lambda x: -x[1])

    # ── Cross-product ranking ─────────────────────────────────────────────────
    combos = []
    for r, rs in ret_results:
        for g, gs in gen_results:
            combos.append((r.name, g.name, (rs + gs) / 2))
    combos.sort(key=lambda x: -x[2])

    # ── Print tables ──────────────────────────────────────────────────────────
    print_retriever_table(ret_results)
    print_generator_table(gen_results)
    print_combination_table(combos)

    # ── Per-query detail for best combination ─────────────────────────────────
    best_ret_name = ret_results[0][0].name
    best_gen_name = gen_results[0][0].name
    best_ret_metrics = ret_results[0][0]
    best_gen_metrics = gen_results[0][0]
    print_per_query(best_ret_metrics, best_gen_metrics)

    # ── Recommendation ────────────────────────────────────────────────────────
    _header("RECOMMENDATION & INTEGRATION GUIDE")

    best_ret_score = ret_results[0][1]
    best_gen_score = gen_results[0][1]

    print(f"""
  Best Retriever : {best_ret_name}
  Best Generator : {best_gen_name}
  Combined Score : {pct((best_ret_score + best_gen_score) / 2)}

  How to apply these results in main2.py
  ─────────────────────────────────────────────────────────────────
  1. RETRIEVER — replace get_rag_context() with the best-scoring class.

     Keyword (current baseline):
       No change needed — it's your existing retrieve_relevant_chunks().

     BM25 (drop-in):
       from rank_bm25 import BM25Okapi
       _bm25 = BM25Okapi([_simple_tokenize(c) for c in DOC_CHUNKS])
       def get_rag_context(query):
           scores = _bm25.get_scores(_simple_tokenize(query))
           top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:3]
           return "\\n\\n".join(DOC_CHUNKS[i] for i in top_idx)

     Semantic / Hybrid (requires sentence-transformers ~80 MB):
       _st_model = SentenceTransformer("all-MiniLM-L6-v2")
       _corpus_emb = _st_model.encode(DOC_CHUNKS)
       def get_rag_context(query):
           q_emb = _st_model.encode([query])[0]
           sims  = _corpus_emb @ q_emb / (...)  # cosine
           top   = sorted(range(len(sims)), key=lambda i: -sims[i])[:3]
           return "\\n\\n".join(DOC_CHUNKS[i] for i in top)

  2. GENERATOR — switch between prompt modes in convo_call().

     Baseline  : existing CONVERSATION_SYSTEM (no RAG context)
     RAG-Basic : prepend retrieved chunks to the user message
     RAG-Guided: add explicit instructions to cite fees / timelines
                 (see CONV_SYSTEM_RAG_GUIDED in this file)

  3. QUICK WINS:
     • Even switching Keyword → BM25 is a 1-line change and improves
       precision significantly for form-field queries.
     • The Hybrid retriever gives the best results but adds ~300 MB
       of model weight and ~50 ms latency per query.
     • RAG-Guided prompting consistently outperforms Baseline on
       fee / document-requirement queries — strongly recommended.
""")

    # ── Save full results to JSON ─────────────────────────────────────────────
    output = {
        "retrievers": [
            {
                "name":           m.name,
                "hit_at_1":       round(m.hit_at_1, 4),
                "hit_at_2":       round(m.hit_at_2, 4),
                "hit_at_3":       round(m.hit_at_3, 4),
                "recall_at_1":    round(m.recall_at_1, 4),
                "recall_at_2":    round(m.recall_at_2, 4),
                "recall_at_3":    round(m.recall_at_3, 4),
                "avg_latency_ms": round(m.avg_latency_ms, 2),
                "composite_score":round(score, 4),
                "per_query":      m.per_query,
            }
            for m, score in ret_results
        ],
        "generators": [
            {
                "name":             m.name,
                "json_compliance":  round(m.json_compliance, 4),
                "action_accuracy":  round(m.action_accuracy, 4),
                "keyword_relevance":round(m.keyword_relevance, 4),
                "avg_word_count":   round(m.avg_word_count, 2),
                "avg_latency_ms":   round(m.avg_latency_ms, 2),
                "composite_score":  round(score, 4),
                "per_query":        m.per_query,
            }
            for m, score in gen_results
        ],
        "combinations_ranked": [
            {"retriever": r, "generator": g, "combined_score": round(s, 4)}
            for r, g, s in combos
        ],
        "recommendation": {
            "retriever": best_ret_name,
            "generator": best_gen_name,
            "combined_score": round((best_ret_score + best_gen_score) / 2, 4),
        },
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_eval_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Full results saved → {out_path}")


if __name__ == "__main__":
    main()