"""
Retrieval-Augmented-Generation layer for preventive-care recommendations.

GuidelineRAG:
  - Embeds the USPSTF-style guideline markdown files in engine/guidelines/
    using sentence-transformers and stores them in a persistent ChromaDB
    collection at engine/chroma_db/.
  - retrieve(query, k)           -> top-k relevant guideline chunks
  - explain(patient, screening)  -> natural-language explanation grounded in
                                    the patient's features and the retrieved
                                    guideline text. Uses a local Ollama model
                                    (default: llama3.2) so no API key is
                                    required.
"""

import os
import re
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE           = os.path.dirname(os.path.abspath(__file__))
_GUIDELINES_DIR = os.path.join(_HERE, "guidelines")
_CHROMA_DIR     = os.path.join(_HERE, "chroma_db")
_COLLECTION     = "uspstf_guidelines"
_EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
_LLM_MODEL      = os.environ.get("PCRE_OLLAMA_MODEL", "llama3.2")


# ---------------------------------------------------------------------------
# Chunking — split each guideline on ## headings
# ---------------------------------------------------------------------------
_SECTION_SPLIT = re.compile(r"\n(?=##\s)")


def _chunk_markdown(text: str) -> list[str]:
    """Split a markdown document into chunks on `## ` section boundaries,
    keeping the leading H1 block as its own chunk."""
    parts = _SECTION_SPLIT.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _load_guidelines(guideline_dir: str) -> list[dict]:
    """Return list of {id, screening, chunk_idx, text} records for every
    guideline file in the directory (skipping README)."""
    records = []
    for fname in sorted(os.listdir(guideline_dir)):
        if not fname.endswith(".md") or fname.lower() == "readme.md":
            continue
        screening = fname[:-3]  # strip .md
        path = os.path.join(guideline_dir, fname)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for i, chunk in enumerate(_chunk_markdown(text)):
            records.append({
                "id":         f"{screening}#{i}",
                "screening":  screening,
                "chunk_idx":  i,
                "text":       chunk,
            })
    return records


# ---------------------------------------------------------------------------
# GuidelineRAG
# ---------------------------------------------------------------------------
class GuidelineRAG:
    """
    Thin wrapper over ChromaDB + sentence-transformers + Ollama.

    Build-once, query-many. The collection is persisted at engine/chroma_db/
    so subsequent instantiations skip re-embedding.
    """

    def __init__(
        self,
        guideline_dir: str = _GUIDELINES_DIR,
        chroma_dir: str = _CHROMA_DIR,
        embed_model: str = _EMBED_MODEL,
        llm_model: str = _LLM_MODEL,
    ) -> None:
        import chromadb
        from chromadb.utils import embedding_functions

        self.llm_model = llm_model
        self._embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model
        )
        self._client = chromadb.PersistentClient(path=chroma_dir)
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION,
            embedding_function=self._embed_fn,
        )

        if self._collection.count() == 0:
            print(f"[RAG] empty collection — indexing guidelines from {guideline_dir}")
            self._index(guideline_dir)
        else:
            print(f"[RAG] loaded existing collection ({self._collection.count()} chunks)")

    # ---------------------------------------------------------------
    # Indexing
    # ---------------------------------------------------------------
    def _index(self, guideline_dir: str) -> None:
        records = _load_guidelines(guideline_dir)
        if not records:
            raise RuntimeError(f"No guideline files found in {guideline_dir}")
        self._collection.add(
            ids       = [r["id"] for r in records],
            documents = [r["text"] for r in records],
            metadatas = [{"screening": r["screening"], "chunk_idx": r["chunk_idx"]}
                         for r in records],
        )
        print(f"[RAG] indexed {len(records)} chunks")

    def reindex(self, guideline_dir: str = _GUIDELINES_DIR) -> None:
        """Drop and rebuild the collection from disk (use after editing .md files)."""
        try:
            self._client.delete_collection(_COLLECTION)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION,
            embedding_function=self._embed_fn,
        )
        self._index(guideline_dir)

    # ---------------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        k: int = 3,
        screening_filter: str | None = None,
    ) -> list[dict]:
        """Return top-k most relevant chunks. Optional filter on screening name."""
        where = {"screening": screening_filter} if screening_filter else None
        res = self._collection.query(
            query_texts=[query],
            n_results=k,
            where=where,
        )
        return [
            {
                "id":        res["ids"][0][i],
                "text":      res["documents"][0][i],
                "screening": res["metadatas"][0][i]["screening"],
                "distance":  res["distances"][0][i] if "distances" in res else None,
            }
            for i in range(len(res["ids"][0]))
        ]

    # ---------------------------------------------------------------
    # Generation
    # ---------------------------------------------------------------
    @staticmethod
    def _patient_summary(patient: dict[str, Any]) -> str:
        """Explicit yes/no for every risk factor so the LLM cannot miss or invent one."""
        sex = {"M": "male", "F": "female"}.get(patient.get("sex"), patient.get("sex"))
        def yn(flag): return "yes" if patient.get(flag) else "no"
        return (
            f"age={patient.get('age')}, sex={sex}, BMI={patient.get('bmi')}, "
            f"smoker={yn('smoker')}, "
            f"diabetes={yn('diabetes')}, "
            f"hypertension={yn('hypertension')}, "
            f"family_history_of_cancer={yn('family_history_cancer')}, "
            f"years_since_last_checkup={patient.get('last_checkup_years')}"
        )

    def explain(
        self,
        patient: dict[str, Any],
        screening: str,
        k: int = 3,
    ) -> dict[str, Any]:
        """
        Generate a patient-specific natural-language explanation for whether
        the given screening applies, grounded in retrieved guideline text.

        Returns {"screening", "explanation", "sources": [chunk_id, ...]}.
        """
        import ollama
        host = os.environ.get("PCRE_OLLAMA_HOST")
        client = ollama.Client(host=host) if host else ollama

        query = (
            f"{screening.replace('_', ' ')} screening criteria for "
            f"{self._patient_summary(patient)}"
        )
        chunks = self.retrieve(query, k=k, screening_filter=screening)
        if not chunks:
            chunks = self.retrieve(query, k=k)

        context = "\n\n---\n\n".join(
            f"[{c['screening']} §{c['id'].split('#')[1]}]\n{c['text']}" for c in chunks
        )

        prompt = f"""You are a clinical decision-support assistant. In 2–3 sentences, \
decide whether the patient meets the criteria for the specified preventive screening, \
based ONLY on the patient profile and guideline excerpts below.

STRICT RULES:
1. The patient profile gives each risk factor as yes or no. Do NOT assume any risk \
factor is present unless it says "yes".
2. Cite the specific threshold from the guidelines (age range, BMI cut-off, pack-years, \
etc.) that makes the patient eligible or ineligible.
3. If the patient does NOT meet the criteria, say so clearly and point to the \
specific criterion they fail.
4. Do not invent criteria that are not in the excerpts.

Patient profile:
{self._patient_summary(patient)}

Screening under consideration: {screening.replace('_', ' ')}

Guideline excerpts:
{context}

Explanation:"""

        response = client.chat(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2},
        )
        explanation = response["message"]["content"].strip()

        return {
            "screening":    screening,
            "explanation":  explanation,
            "sources":      [c["id"] for c in chunks],
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rag = GuidelineRAG()

    print("\n--- retrieve() test ---")
    for hit in rag.retrieve("screening for a 60-year-old woman with family history", k=3):
        first_line = hit["text"].splitlines()[0][:80]
        print(f"  {hit['screening']:25s}  id={hit['id']:30s}  {first_line}")

    patient = {
        "patient_id": "P00042",
        "age": 63, "sex": "F", "bmi": 29.4,
        "smoker": 0, "diabetes": 1, "hypertension": 1,
        "family_history_cancer": 1, "last_checkup_years": 2.5,
    }

    print("\n--- explain() tests ---")
    for screening in ["mammography", "lung_cancer", "diabetes_screening"]:
        result = rag.explain(patient, screening)
        print(f"\n=== {screening} ===")
        print(result["explanation"])
        print(f"sources: {result['sources']}")
