import sys
sys.path.insert(0, "backend")
import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from app.rag.document_loader import load_company_documents, load_all_documents
from app.rag.chunker import chunk_documents, Chunk
from app.rag.embeddings import embed_query
from app.rag.vector_store import search_vectors

# Domain synonym & acronym expansions
EXPANSIONS = {
    r"\bmou\b": "mou form f unified sales contract",
    r"\bnoc\b": "noc no objection certificate developer approval",
    r"\bejari\b": "ejari tenancy registration tenancy contract",
    r"\bdewa\b": "dewa dubai electricity water authority utility deposit",
    r"\bdld\b": "dld dubai land department 4% transfer fee",
    r"\brdsc\b": "rdsc rental dispute settlement centre tribunal",
    r"\bexpats?\b": "expat expatriate resident non-uae resident",
    r"\bcheques?\b": "cheques payments annual rent rental installments",
    r"\bdeposit\b": "security deposit 5% 10% unfurnished furnished",
    r"\bcancel\b": "cancel cancellation notice 24 hours viewing",
    r"\boffice\b": "head office marina plaza operating hours 9 am",
    r"\bhours\b": "operating hours sunday thursday 9 am 6 pm",
}

def expand_query(q: str) -> str:
    q_norm = q.lower()
    for pattern, expansion in EXPANSIONS.items():
        if re.search(pattern, q_norm):
            q_norm = f"{q_norm} {expansion}"
    return q_norm

def tokenize(text: str) -> List[str]:
    clean = re.sub(r"[^\w\s%]", " ", text.lower())
    return [t for t in clean.split() if len(t) > 1]

class BM25Index:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.doc_len = [len(tokenize(c.text)) for c in chunks]
        self.avg_dl = sum(self.doc_len) / max(1, len(self.doc_len))
        self.k1 = 1.5
        self.b = 0.75
        
        # Build inverted index
        self.df: Counter = Counter()
        self.inverted: List[Counter] = []
        for c in chunks:
            tokens = tokenize(c.text)
            term_freq = Counter(tokens)
            self.inverted.append(term_freq)
            for t in term_freq:
                self.df[t] += 1
        
        self.N = len(chunks)
        self.idf: Dict[str, float] = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 10, doc_type_filter: Optional[str] = None) -> List[Tuple[int, float]]:
        tokens = tokenize(expand_query(query))
        scores: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self.inverted):
            chunk = self.chunks[idx]
            if doc_type_filter and chunk.metadata.get("doc_type") != doc_type_filter:
                continue
            dl = self.doc_len[idx]
            score = 0.0
            for t in tokens:
                if t in tf:
                    f = tf[t]
                    numerator = f * (self.k1 + 1.0)
                    denominator = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                    score += self.idf.get(t, 0.0) * (numerator / denominator)
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

# Load and chunk docs
company_docs = load_company_documents()
chunks = chunk_documents(company_docs)
bm25 = BM25Index(chunks)

print(f"Indexed {len(chunks)} chunks for BM25.")

# Test retrieval on 14.5 dataset
with open("backend/tests/evaluation/datasets/fresh_heldout_14_5.json", "r", encoding="utf-8") as f:
    eval_cases = json.load(f)

rag_cases = [c for c in eval_cases if c.get("category") == "rag_grounded"]
print(f"Testing on {len(rag_cases)} RAG cases...")

hits_1 = 0
hits_3 = 0
hits_5 = 0
mrr = 0.0
total = 0

for c in rag_cases:
    gold = (c.get("gold_doc") or "").lower()
    if not gold:
        continue
    total += 1
    query = c["input"]
    
    # 1. Dense search
    exp_q = expand_query(query)
    q_vec = embed_query(exp_q)
    dense_hits = search_vectors(q_vec, top_k=10)
    # Filter out property chunks from dense
    dense_company_hits = [h for h in dense_hits if h.get("metadata", {}).get("doc_type") != "property"]
    
    # 2. BM25 search
    bm25_hits = bm25.search(query, top_k=10)
    
    # 3. RRF Fusion
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    
    for rank, h in enumerate(dense_company_hits, 1):
        key = f"{h['metadata'].get('source')}::{h['metadata'].get('chunk_index')}"
        chunk_map[key] = h
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (0.6 / (60.0 + rank))
        
    for rank, (c_idx, score) in enumerate(bm25_hits, 1):
        ch = chunks[c_idx]
        key = f"{ch.metadata.get('source')}::{ch.metadata.get('chunk_index')}"
        if key not in chunk_map:
            chunk_map[key] = {
                "text": ch.text,
                "score": score,
                "metadata": ch.metadata,
            }
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (0.4 / (60.0 + rank))
        
    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    top_fused = [chunk_map[k] for k, _ in fused[:5]]
    
    found = False
    for rank, item in enumerate(top_fused, 1):
        src = (item.get("metadata", {}).get("source") or "").lower()
        if gold in src or src in gold:
            if rank == 1: hits_1 += 1
            if rank <= 3: hits_3 += 1
            if rank <= 5: hits_5 += 1
            mrr += 1.0 / rank
            found = True
            break
            
    if not found:
        print(f"FAILED: {c['id']} | Q: {query} | Gold: {gold} | Top-3 actual: {[x['metadata'].get('source') for x in top_fused[:3]]}")

print(f"\n--- HYBRID RETRIEVAL RESULTS ---")
print(f"Total: {total}")
print(f"Recall@1: {hits_1}/{total} ({hits_1/total:.2%})")
print(f"Recall@3: {hits_3}/{total} ({hits_3/total:.2%})")
print(f"Recall@5: {hits_5}/{total} ({hits_5/total:.2%})")
print(f"MRR: {mrr/total:.3f}")
