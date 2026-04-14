#!/usr/bin/env python3
import argparse
import time
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval import models
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from csml.evaluate import generate_metrics, save_metrics
from csml.dataset import corpus_loader
from csml.bm25 import BM25Impl

def weighted_sum_fusion(
    results_list: list[dict[str, dict[str, float]]],
    weights: list[float],
) -> dict[str, dict[str, float]]:
    """Combine multiple result sets using weighted normalized score sum.

    Scores are min-max normalized per query per retriever before combining.
    """
    fused = {}

    for query_id in results_list[0]:
        doc_scores = {}

        for results, weight in zip(results_list, weights):
            if query_id not in results:
                continue

            scores = results[query_id]
            if not scores:
                continue

            # Min-max normalize
            vals = list(scores.values())
            min_s, max_s = min(vals), max(vals)
            denom = max_s - min_s if max_s != min_s else 1.0

            for doc_id, score in scores.items():
                norm_score = (score - min_s) / denom
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                doc_scores[doc_id] += weight * norm_score

        fused[query_id] = doc_scores

    return fused

def reciprocal_rank_fusion(
    results_list: list[dict[str, dict[str, float]]],
    k: int = 60,
) -> dict[str, dict[str, float]]:
    """Combine multiple result sets using Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank_i)) across all result sets.
    k=60 is the standard value from the original paper (Cormack et al., 2009).
    """
    fused = {}

    for query_id in results_list[0]:
        doc_scores = {}

        for results in results_list:
            if query_id not in results:
                continue
            # Sort by score descending to get ranks
            ranked_docs = sorted(
                results[query_id].items(),
                key=lambda x: x[1],
                reverse=True,
            )
            for rank, (doc_id, _) in enumerate(ranked_docs, start=1):
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = 0.0
                doc_scores[doc_id] += 1.0 / (k + rank)

        fused[query_id] = doc_scores

    return fused

def retrieve(dataset: str, model_name: str, apply_rrf: bool = False):
    corpus, queries, qrels = corpus_loader(dataset)
    
    start_time = time.perf_counter()
    bm25_model = BM25Impl(apply_stemming=True)
    bm25_retriever = EvaluateRetrieval(bm25_model)
    bm25_results = bm25_retriever.retrieve(corpus, queries)
    
    dense_model = DRES(models.SentenceBERT(model_name), batch_size=128)
    dense_retriever = EvaluateRetrieval(dense_model, score_function="cos_sim")
    dense_results = dense_retriever.retrieve(corpus, queries)

    if apply_rrf:
        print("Applying Reciprocal Rank Fusion for hybrid retrieval...")
        hybrid_results = reciprocal_rank_fusion([bm25_results, dense_results], k=60)
    else:
        print("Applying Weighted Sum Fusion for hybrid retrieval...")
        # same weight for both retrievers
        hybrid_results = weighted_sum_fusion([bm25_results, dense_results], weights=[0.5, 0.5])

    elapsed = time.perf_counter() - start_time
    evaluation_metrics = generate_metrics(qrels, hybrid_results)
    
    method = "hybrid-rrf" if apply_rrf else "hybrid-weighted"
    
    save_metrics(evaluation_metrics, dataset, method, "metrics", model_name, 
                 total_queries=len(queries), elapsed_time=elapsed, stemming=True)
    return evaluation_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--rrf", action='store_true', help="Apply Reciprocal Rank Fusion")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2", help="Bi-encoder model to use (default: all-MiniLM-L6-v2 [lightweight model for retrieval])")
    parser.add_argument("--metrics_folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    args = parser.parse_args()

    _ = retrieve(args.dataset, args.model_name, args.rrf)
    print("Hybrid retrieval and evaluation completed.")