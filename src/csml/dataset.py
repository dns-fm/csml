import os
import pathlib
from beir import util
from beir.datasets.data_loader import GenericDataLoader


def download_to_local(dataset: str = "scifact") -> str:
    #### Download scifact.zip (default) and unzip the dataset
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    # The dataset will be downloaded to the "datasets" folder in the root of the project
    out_dir = os.path.join(pathlib.Path(__file__).parent.absolute(), "..", "..", "datasets")
    data_path = util.download_and_unzip(url, out_dir)
    return data_path


def corpus_loader(data_path: str, split: str = "test") -> tuple[dict, dict, dict]:
    """
    Utility function to load the corpus from the data path. This can be used for retrieval and reranking.
    Split is used for fine tuning the reranker, and test split is used for retrieval evaluation.
    Args:
        data_path (str): The path to the dataset.
        split (str): The split to load (default: "test" [Evaluation split]).
    """
    local_path = download_to_local(data_path)
    corpus, queries, qrels = GenericDataLoader(local_path).load(split=split)
    return corpus, queries, qrels
