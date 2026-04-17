#!/usr/bin/env python3
import argparse
import time
from beir.retrieval.evaluation import EvaluateRetrieval
from csml.bm25 import BM25Impl
from csml.dataset import corpus_loader
from csml.evaluate import generate_metrics, save_metrics
from beir.reranking import Rerank
from beir.reranking.models import CrossEncoder

def retrieve(stemming: bool, dataset: str, cross_encoder_model: str, metrics_folder: str):
    corpus, queries, qrels = corpus_loader(dataset)
    # bm25 retrieval
    model = BM25Impl(apply_stemming=stemming)
    retriever = EvaluateRetrieval(model)
    start_time = time.perf_counter()
    bm25_results = retriever.retrieve(corpus, queries)
    # reranking
    cross_encoder = CrossEncoder(cross_encoder_model)
    reranker = Rerank(cross_encoder, batch_size=128)
    rerank_results = reranker.rerank(corpus, queries, bm25_results, top_k=100)    
    elapsed = time.perf_counter() - start_time
    
    evaluation_metrics = generate_metrics(qrels, rerank_results)
    save_metrics(evaluation_metrics, dataset, "cross-ranker", metrics_folder, cross_encoder_model, 
                 total_queries=len(queries), elapsed_time=elapsed, stemming=stemming)
    return evaluation_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stemming", type=bool, default=True, help="Apply stemming")
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--cross_encoder_model", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="Cross-encoder model to use (default: cross-encoder/ms-marco-MiniLM-L-6-v2 [lightweight model for reranking])")
    parser.add_argument("--metrics_folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    args = parser.parse_args()

    _ = retrieve(args.stemming, args.dataset, args.cross_encoder_model, args.metrics_folder)
    print("Cross-ranker retrieval and reranking completed.")
