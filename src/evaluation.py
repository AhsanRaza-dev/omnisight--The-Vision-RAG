"""
RAGAS evaluation of a single Q&A turn.

Computes the "RAG triad" style metrics (faithfulness, answer relevancy) for the
most recent answer using the same HuggingFace LLM and local embeddings the app
already runs on. RAGAS' API moves around between releases, so everything is
imported lazily and guarded - the UI shows a friendly message instead of
crashing if the installed version is incompatible.
"""
from typing import Dict, List, Optional


def evaluate_answer(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
) -> Dict:
    """
    Return a dict like ``{"faithfulness": 0.83, "answer_relevancy": 0.91}``.

    On any failure returns ``{"error": "<reason>"}`` so the caller can render a
    message rather than blow up.
    """
    if not answer or not contexts:
        return {"error": "Need an answer and at least one source chunk to evaluate."}

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper

        from src.graph import get_llm
        from src.local_embeddings import LocalHFEmbeddings

        wrapped_llm = LangchainLLMWrapper(get_llm())
        wrapped_emb = LangchainEmbeddingsWrapper(LocalHFEmbeddings(model_name="BAAI/bge-m3"))

        row = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }
        metrics = [faithfulness, answer_relevancy]
        if ground_truth:
            row["ground_truth"] = [ground_truth]

        dataset = Dataset.from_dict(row)
        result = evaluate(
            dataset,
            metrics=metrics,
            llm=wrapped_llm,
            embeddings=wrapped_emb,
            raise_exceptions=False,
        )

        # Normalise across RAGAS return shapes (dict-like or pandas-backed).
        scores: Dict[str, float] = {}
        try:
            df = result.to_pandas()
            for col in ("faithfulness", "answer_relevancy"):
                if col in df.columns:
                    scores[col] = round(float(df[col].iloc[0]), 3)
        except Exception:
            for col in ("faithfulness", "answer_relevancy"):
                try:
                    scores[col] = round(float(result[col]), 3)
                except Exception:
                    pass

        return scores or {"error": "RAGAS returned no scores."}

    except ImportError as e:
        return {"error": f"RAGAS not available: {e}"}
    except Exception as e:  # pragma: no cover - defensive
        return {"error": f"Evaluation failed: {e}"}
