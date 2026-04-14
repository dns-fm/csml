import json
import ast
import pathlib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
 
 
ALIASES = {
    "bm25": "BM25",
    "bi-encoder": "Bi-Encoder",
    "hybrid-weighted": "Hybrid Weighted",
    "hybrid-rrf": "Hybrid RRF",
    "cross-ranker": "Cross-Encoder",
}

def alias(method: str, stemming: bool) -> str:
    if method == "bm25" and stemming:
        return "BM25 Stemmer"
    return ALIASES.get(method, method)


def setup_style():
    """Configure matplotlib/seaborn for publication-quality output."""    
    sns.set_context("paper", font_scale=1.3)
    sns.set_style("ticks", {"axes.spines.top": False, "axes.spines.right": False})
    sns.set_palette("colorblind")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def get_metrics_from_folder(metrics_folder: str, explode: bool = False) -> pd.DataFrame:
    metrics_files = list(pathlib.Path(metrics_folder).rglob("*.json"))
    all_metrics = []
    for file in metrics_files:
        with open(file, "r") as f:
            metrics = json.load(f)
            
            if explode:
                ndgc = metrics.pop('ndcg')
                mapk = metrics.pop('map')
                precision = metrics.pop('precision')
                recall = metrics.pop('recall')

                unpacked = pd.concat([
                    pd.DataFrame([metrics]),
                    pd.DataFrame([ndgc]),
                    pd.DataFrame([mapk]),
                    pd.DataFrame([precision]),
                    pd.DataFrame([recall]),
                ], axis=1)
                all_metrics.append(unpacked)

            else:
                all_metrics.append(metrics)
    
    if explode:
        df = pd.concat(all_metrics, ignore_index=True)
    else:
        df = pd.DataFrame(all_metrics)
    df["method_name"] = df.apply(lambda x: alias(x["method"], x["stemming"]), axis=1)
    return df
