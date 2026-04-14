#!/usr/bin/env python3
import argparse
import time
from beir.retrieval.evaluation import EvaluateRetrieval
from csml.bm25 import BM25Impl
from csml.evaluate import generate_metrics, save_metrics
from csml.dataset import corpus_loader

def retrieve(apply_stemming: bool, dataset: str):
    corpus, queries, qrels = corpus_loader(dataset)
    
    model = BM25Impl(apply_stemming=apply_stemming)
    retriever = EvaluateRetrieval(model)
    start_time = time.perf_counter()
    bm25_results = retriever.retrieve(corpus, queries)
    elapsed = time.perf_counter() - start_time
    print(f"BM25 retrieval time: {elapsed:.4f} seconds")
    
    evaluation_metrics = generate_metrics(qrels, bm25_results)
    save_metrics(evaluation_metrics, dataset, "bm25", "metrics", "BM25", 
                 total_queries=len(queries), elapsed_time=elapsed, stemming=apply_stemming)
    return evaluation_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stemming", action='store_true', help="Apply stemming")
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--metrics_folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    args = parser.parse_args()

    retrieve(args.stemming, args.dataset)
    print("BM25 retrieval and evaluation completed.")
