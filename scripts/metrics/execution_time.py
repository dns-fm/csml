#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from csml.analysis import get_metrics_from_folder, setup_style

setup_style()

def main(metrics_folder: str, figures_folder: str):
    df = get_metrics_from_folder(metrics_folder)
    df = df.sort_values("execution_time", ascending=True)

    fig, ax = plt.subplots(figsize=(4.5, 4), sharey=False)    
    
    sns.set_theme()
    sns.barplot(
        data=df,
        x="execution_time",
        y="method_name",
        hue="method_name",
        ax=ax,
        orient="h",
        legend=False,
        errorbar=None,
        order=df["method_name"],
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1fs", fontsize=8, padding=5)

    fig_folder = Path(figures_folder)
    fig_folder.mkdir(parents=True, exist_ok=True)
    
    ax.set_xscale("log")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("")
    ax.set_title("Execution time", fontweight="bold")
    fig.suptitle("Total Execution Time by Method and Dataset", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{figures_folder}/execution_time.png")
    print(f"Saved: {figures_folder}/execution_time.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    parser.add_argument("--figures-folder", type=str, default="figures", help="Folder to save figures")
    args = parser.parse_args()
    main(metrics_folder=args.metrics_folder, figures_folder=args.figures_folder)