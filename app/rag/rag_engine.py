from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import networkx as nx


class RAGEngine:
	def __init__(self):
		self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
		self.corpus_chunks: List[str] = []
		self.chunk_embeddings: np.ndarray = np.zeros((0, 384), dtype=np.float32)
		self.bm25: BM25Okapi | None = None
		self.graph: nx.DiGraph | None = None

	def build_index(self, chunks: List[str], graph: nx.DiGraph):
		self.corpus_chunks = chunks
		self.chunk_embeddings = self.encoder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
		self.bm25 = BM25Okapi([c.split() for c in chunks]) if chunks else None
		self.graph = graph.graph if hasattr(graph, "graph") else graph

	def reindex_after_graph_update(self, graph: nx.DiGraph):
		# For simplicity, we keep the chunk index as-is; in a richer system we would
		# incorporate node properties into embeddings or regenerate a node-text index.
		self.graph = graph.graph if hasattr(graph, "graph") else graph

	def _retrieve(self, query: str, k: int = 5) -> List[Tuple[int, float]]:
		if not self.corpus_chunks:
			return []
		q_emb = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
		# cosine similarity with numpy only
		if self.chunk_embeddings.size == 0:
			return []
		cos = np.dot(self.chunk_embeddings, q_emb)
		semantic_top = np.argsort(cos)[::-1][:k]
		results = [(int(idx), float(cos[idx])) for idx in semantic_top]
		# Combine with BM25 scores for robustness
		if self.bm25 is not None:
			bm25_scores = self.bm25.get_scores(query.split())
			for i, (idx, sim) in enumerate(results):
				results[i] = (idx, sim + 0.2 * float(bm25_scores[idx]))
			results.sort(key=lambda x: x[1], reverse=True)
		return results[:k]

	def answer(self, query: str) -> str:
		top = self._retrieve(query, k=5)
		if not top:
			return "No relevant information found."
		context = "\n".join([self.corpus_chunks[idx] for idx, _ in top])
		graph_hint = self._graph_hint(query)
		# Simple extractive approach
		return self._synthesize_answer(query, context, graph_hint)

	def _graph_hint(self, query: str) -> str:
		if self.graph is None or self.graph.number_of_nodes() == 0:
			return ""
		# Find nodes whose labels appear in the query
		hints: List[str] = []
		q = query.lower()
		for n, data in self.graph.nodes(data=True):
			label = str(data.get("label", n)).lower()
			if label and label in q:
				neighbors = list(self.graph.successors(n))[:5]
				if neighbors:
					neighbors_txt = ", ".join([str(self.graph.nodes[x].get("label", x)) for x in neighbors])
					hints.append(f"{data.get('label', n)} related to: {neighbors_txt}")
		return "\n".join(hints[:3])

	def _synthesize_answer(self, query: str, context: str, graph_hint: str) -> str:
		# Heuristic answer: pick sentences containing key terms from the query
		q_terms = [t for t in query.lower().split() if len(t) > 3]
		sentences = [s.strip() for s in context.split(".") if s.strip()]
		ranked: List[Tuple[str, int]] = []
		for s in sentences:
			score = sum(1 for t in q_terms if t in s.lower())
			if score > 0:
				ranked.append((s, score))
		ranked.sort(key=lambda x: x[1], reverse=True)
		best = ". ".join([s for s, _ in ranked[:3]])
		if not best:
			best = sentences[0] if sentences else context[:300]
		if graph_hint:
			return f"{best}. {graph_hint}".strip()
		return best.strip()


