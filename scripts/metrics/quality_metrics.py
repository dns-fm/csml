#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from csml.analysis import get_metrics_from_folder, setup_style

setup_style()

def main(metrics_folder: str, figures_folder: str):
    df = get_metrics_from_folder(metrics_folder, explode=True)

    metric_types = ["NDCG", "MAP", "Recall", "P"]
    metric_alias = {"NDCG": "NDCG", "MAP": "MAP", "Recall": "Recall", "P": "Precision"}
    values = [1, 3, 5, 10, 100, 1000]
    
    for metric_type in metric_types:
        metric_labels = [f"{metric_type}@{k}" for k in values]
        columns = ["method_name"] + metric_labels
         
        df_metric = df[columns].copy()    
        df_metric = df_metric.melt(id_vars=["method_name"], var_name='Metric', value_name=metric_type)
        df_metric['position'] = df_metric['Metric'].apply(lambda x: values.index(int(x.split('@')[1])))
        
        fig, ax = plt.subplots(figsize=(4.5, 3.8), sharey=True)
        sns.lineplot(
            data=df_metric,
            x="position",
            y=metric_type,
            hue="method_name",
            style="method_name",
            markers=True,
            dashes=True,
            markersize=6,
            linewidth=1.8,
            ax=ax,
            errorbar=None,
        )

        # k_values = sorted(df[df["metric_type"] == metric_type]["k"].unique())
        ax.set_xticks(list(range(1, len(values) + 1)))
        ax.set_xticklabels([f"{k}" for k in values])
        ax.set_xlabel("k")
        ax.set_ylabel(metric_alias[metric_type])
        ax.set_title(f"{metric_alias[metric_type]}@k", fontweight="bold")

        # Only show legend on last subplot
        ax.legend(
            fontsize=7,
            title="Method",
            title_fontsize=8,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
            edgecolor="#cccccc",
        )

        # ax.set_ylabel(metric_labels[metric_type])
        # fig.suptitle(f"{metric_labels[metric_type]} Across Cutoffs", fontweight="bold", y=1.02)
        fig.tight_layout()

        # fname = metric_type.lower().replace("@", "")
        fig.savefig(f"{figures_folder}/{metric_alias[metric_type]}.png")
        plt.close(fig)
        print(f"Saved: {figures_folder}/{metric_alias[metric_type]}.png")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-folder", type=str, default="metrics", help="Folder to save evaluation metrics")
    parser.add_argument("--figures-folder", type=str, default="figures", help="Folder to save figures")
    args = parser.parse_args()
    main(metrics_folder=args.metrics_folder, figures_folder=args.figures_folder)