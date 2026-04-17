#!/usr/bin/env python3
import argparse
import time
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval import models
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from csml.evaluate import generate_metrics, save_metrics
from csml.dataset import corpus_loader


def retrieve(dataset: str, model_name: str, metrics_folder: str):
    corpus, queries, qrels = corpus_loader(dataset)
    
    model = DRES(
        models.SentenceBERT(model_name),
        batch_size=128,
    )
    retriever = EvaluateRetrieval(model, score_function="cos_sim")
    start_time = time.perf_counter()
    results = retriever.retrieve(corpus, queries)
    elapsed = time.perf_counter() - start_time
    evaluation_metrics = generate_metrics(qrels, results)
    save_metrics(evaluation_metrics, dataset, "bi-encoder", metrics_folder, model_name, 
                 total_queries=len(queries), elapsed_time=elapsed, stemming=False)
    return evaluation_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2", help="Bi-encoder model to use (default: all-MiniLM-L6-v2 [lightweight model for retrieval])")
    parser.add_argument("--metrics_folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    args = parser.parse_args()

    _ = retrieve(args.dataset, args.model_name, args.metrics_folder)
    print("Bi-encoder retrieval and evaluation completed.")