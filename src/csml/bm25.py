"""_summary_
Implements BM25 retrieval using an in-memory implementation. This is a simple implementation that does not require an Elasticsearch instance. It is useful for small datasets and for testing purposes.
Adapted from the BM25 implementation in BEIR: https://github.com/beir-cellar/beir/blob/main/beir/retrieval/search/lexical/bm25_search.py
"""
import logging
import bm25s
import Stemmer
from beir.retrieval.search import BaseSearch

logger = logging.getLogger(__name__)

class BM25Impl(BaseSearch):
    def __init__(self, initialize: bool = True, apply_stemming=False, **kwargs):
        super().__init__()
        self.initialize = initialize
        self.apply_stemming = apply_stemming
        self.stemmer = Stemmer.Stemmer("english")
        self.retriever = bm25s.BM25()
        logger.info(f"Initialized BM25Impl with stemming={apply_stemming}")
        self.corpus_index = None
        self.corpus = None
    
    def _index_corpus(self, corpus):
        self.corpus_index = [{"id": k, "title": v["title"], "text": v["text"]} for k, v in corpus.items()]
        corpus_lst = [entry["title"] + " " + entry["text"] for entry in self.corpus_index]
        corpus_tokens = self.encode(corpus_lst)
        self.retriever.index(corpus_tokens)
    
    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        *args,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        if self.initialize:  
            self._index_corpus(corpus)

        search_results = {}
        for query_id, query in queries.items():
            query_tokens = self.encode(query)
            results, scores = self.retriever.retrieve(query_tokens, k=top_k+1)
            docs = []
            for index in range(results.shape[1]):
                doc, score = results[0, index], scores[0, index]
                doc_id = self.corpus_index[int(doc)]['id']
                if doc_id != query_id:
                    docs.append((doc_id, float(score)))
            search_results[query_id] = dict(docs[:top_k])
        return search_results
    
    def encode(self, text: str) -> list:
        if self.apply_stemming:
            tokens = bm25s.tokenize(text, stemmer=self.stemmer)
        else:
            tokens = bm25s.tokenize(text)
        return tokens

    def search_from_files(self, query, path):
        pass