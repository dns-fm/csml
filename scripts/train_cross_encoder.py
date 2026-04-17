#!/usr/bin/env python3
import argparse
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
from sentence_transformers import CrossEncoderTrainingArguments
from datasets import Dataset as TrainDataset
from csml import dataset

def main(dataset_name: str, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", output_path: str = "models/cross-encoder-scifact"):
    corpus, queries, qrels = dataset.corpus_loader(dataset_name, "train")
    
    # Build training pairs with labels
    rows = []
    for query_id, doc_dict in qrels.items():
        query_text = queries[query_id]
        positive_docs = set(doc_dict.keys())

        for doc_id, relevance in doc_dict.items():
            doc_text = corpus[doc_id]["title"] + " " + corpus[doc_id]["text"]
            rows.append({"query": query_text, "passage": doc_text, "label": float(relevance > 0)})

        # Add hard negatives (sample from corpus)
        import random
        neg_ids = random.sample([d for d in corpus if d not in positive_docs], k=min(5, len(corpus)))
        for neg_id in neg_ids:
            doc_text = corpus[neg_id]["title"] + " " + corpus[neg_id]["text"]
            rows.append({"query": query_text, "passage": doc_text, "label": 0.0})

    train_dataset = TrainDataset.from_list(rows)
    
    # train cross-encoder    
    ce = CrossEncoder(model_name)

    training_args = CrossEncoderTrainingArguments(
        output_dir=output_path,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
    )

    ce_rainer = CrossEncoderTrainer(
        model=ce,
        args=training_args,
        train_dataset=train_dataset,
        loss=BinaryCrossEntropyLoss(ce),
    )

    ce_rainer.train()
    ce.save(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--model_name", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="Cross-encoder model to use (default: cross-encoder/ms-marco-MiniLM-L-6-v2)")
    parser.add_argument("--output_path", type=str, default="models/cross-encoder-scifact", help="Folder to save the trained model")
    args = parser.parse_args()
    
    _ = main(dataset_name=args.dataset, model_name=args.model_name, output_path=args.output_path)
    print("Cross-encoder training completed.")