#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from csml.analysis import get_metrics_from_folder, setup_style

setup_style()

def main(metrics_folder: str, figures_folder: str, cutoff: int = 10):
    df = get_metrics_from_folder(metrics_folder, explode=True)
    metric_name = f"NDCG@{cutoff}"
    fig, ax = plt.subplots(figsize=(10, 6), sharey=True)
  

    sns.scatterplot(
        data=df,
        x="execution_time",
        y=metric_name,
        hue="method",
        style="method",
        s=120,
        ax=ax,
    )

    
    ax.set_xscale("log")
    ax.set_xlabel("Execution Time (s)")
    # ax.set_title(f"{metric_name} vs Execution Time", fontweight="bold")

    # Only show legend on last subplot
    ax.legend(
        fontsize=9,
        title="Method",
        title_fontsize=8,
        loc="lower right",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        edgecolor="#cccccc",
    )

    ax.set_ylabel(metric_name)
    ax.set_title(f"Quality vs Efficiency Trade-off ({metric_name})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{figures_folder}/tradeoff_{metric_name.lower()}_time.png")
    print(f"Saved: {figures_folder}/tradeoff_{metric_name.lower()}_time.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    parser.add_argument("--figures-folder", type=str, default="figures", help="Folder to save figures")
    parser.add_argument("--cutoff", type=int, default=10, help="Cutoff for NDCG metric")
    args = parser.parse_args()
    main(metrics_folder=args.metrics_folder, figures_folder=args.figures_folder, cutoff=args.cutoff)
