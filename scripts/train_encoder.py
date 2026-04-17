#!/usr/bin/env python3
import argparse
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from csml import dataset

def main(dataset_name: str, model_name: str = "BAAI/bge-large-en-v1.5", output_path: str = "models/dense-scifact"  ):
    corpus, queries, qrels = dataset.corpus_loader(dataset_name, "train")
    
    # Build training pairs from qrels
    train_examples = []
    for query_id, doc_dict in qrels.items():
        query_text = queries[query_id]
        for doc_id, relevance in doc_dict.items():
            if relevance > 0:
                doc = corpus[doc_id]
                doc_text = doc["title"] + " " + doc["text"]
                train_examples.append(InputExample(texts=[query_text, doc_text]))
                
    model = SentenceTransformer(model_name)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=3,
        output_path=output_path,
    )
    model.save(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="scifact", help="specify dataset name (default: scifact)")
    parser.add_argument("--model_name", type=str, default="all-MiniLM-L6-v2", help="Bi-encoder model to use (default: all-MiniLM-L6-v2 [lightweight model for retrieval])")
    parser.add_argument("--output_path", type=str, default="models/dense-scifact", help="Folder to save the trained model")
    args = parser.parse_args()
    
    _ = main(dataset_name=args.dataset, model_name=args.model_name, output_path=args.output_path)
    print("Bi-encoder training completed.")