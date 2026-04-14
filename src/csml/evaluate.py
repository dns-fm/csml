import json
import pathlib
from dataclasses import dataclass
from beir.retrieval.evaluation import EvaluateRetrieval


@dataclass
class EvaluationMetrics:
    ndcg: dict
    map: dict
    recall: dict
    precision: dict

def get_metrics_file_name(metrics_folder: str, dataset: str, method: str, model_name: str, stemming: bool = False) -> pathlib.Path:
    stemming = "regular" if not stemming else "stemming"
    metrics_file = pathlib.Path(f"{metrics_folder}/{dataset}/{method}/{stemming}/{model_name}.json")
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    return metrics_file

def generate_metrics(qrels: dict, results: dict, k_values: list = None) -> EvaluationMetrics:
    if k_values is None:
        k_values = [1, 3, 5, 10, 100, 1000]
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results, k_values)
    evaluation_metrics = EvaluationMetrics(ndcg=ndcg, map=_map, recall=recall, precision=precision)
    return evaluation_metrics

def save_metrics(evaluation_metrics: EvaluationMetrics, 
                 dataset: str, method_name: str, metrics_folder: str, model_name: str,
                 total_queries: int, elapsed_time: float, stemming: bool = False):

    metrics = {
        "execution_time": elapsed_time,
        "total_queries": total_queries,
        "queries_per_second": total_queries / elapsed_time,
        "dataset": dataset,
        "method": method_name,
        "type": "lexical" if method_name == "BM25" else "semantic",
        "model_name": model_name,
        "stemming": stemming,
        "ndcg": evaluation_metrics.ndcg,
        "map": evaluation_metrics.map,
        "recall": evaluation_metrics.recall,
        "precision": evaluation_metrics.precision
    }

    metrics_file = get_metrics_file_name(metrics_folder, dataset, method_name, model_name, stemming)
    with open(metrics_file, "w") as f:
        json.dump(metrics, f)
