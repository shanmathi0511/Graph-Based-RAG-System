from typing import Dict, Tuple, List, Optional, Any
import networkx as nx
import re
import itertools


class GraphManager:
	def __init__(self):
		self.graph = nx.DiGraph()

	def reset(self):
		self.graph = nx.DiGraph()

	def build_from_text(self, text: str):
		self.reset()
		# Minimalistic entity extraction: title-like sections and proper nouns
		entities = self._extract_entities(text)
		for ent_id, props in entities.items():
			self.graph.add_node(ent_id, **props)
		# Relationship extraction: co-occurrence within the same sentence/section
		for (a, b) in self._infer_relationships(text, entities):
			if a != b:
				self.graph.add_edge(a, b, relation="related_to")

	def _extract_entities(self, text: str) -> Dict[str, Dict[str, Any]]:
		entities: Dict[str, Dict[str, Any]] = {}
		lines = [l.strip() for l in text.splitlines() if l.strip()]
		section_pattern = re.compile(r"^(Section|Policy|Clause)\s+([0-9]+(\.[0-9]+)*)[:\-\s]+(.+)$", re.I)
		for line in lines:
			m = section_pattern.match(line)
			if m:
				section_num = m.group(2)
				title = m.group(4).strip()
				node_id = f"Policy_Section_{section_num}"
				entities[node_id] = {"label": title, "type": "section", "text": line}
		# Fallback: top-N capitalized phrases as entities
		candidates = re.findall(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b", text)
		for phrase, _ in itertools.zip_longest(candidates[:50], [], fillvalue=None):
			if not phrase:
				continue
			node_id = phrase.replace(" ", "_")
			if node_id not in entities:
				entities[node_id] = {"label": phrase, "type": "entity"}
		return entities

	def _infer_relationships(self, text: str, entities: Dict[str, Dict[str, Any]]) -> List[Tuple[str, str]]:
		sentences = re.split(r"(?<=[.!?])\s+", text)
		entity_ids = list(entities.keys())
		pairs: List[Tuple[str, str]] = []
		for s in sentences:
			mentions = []
			for eid in entity_ids:
				label = entities[eid].get("label", eid).lower()
				if label and label in s.lower():
					mentions.append(eid)
			for a, b in itertools.combinations(set(mentions), 2):
				pairs.append((a, b))
				pairs.append((b, a))
		return pairs

	def modify_node(self, node_id: str, new_details: Optional[str], properties: Dict[str, Any]) -> bool:
		if node_id not in self.graph:
			return False
		if new_details is not None:
			# Update both label and text if provided
			self.graph.nodes[node_id]["label"] = new_details
			self.graph.nodes[node_id]["text"] = new_details
		for k, v in properties.items():
			self.graph.nodes[node_id][k] = v
		return True

	def delete_node(self, node_id: str) -> bool:
		if node_id not in self.graph:
			return False
		self.graph.remove_node(node_id)
		return True

	def add_edge(self, source_id: str, target_id: str, relation: str, properties: Dict[str, Any]) -> bool:
		if source_id not in self.graph or target_id not in self.graph:
			return False
		self.graph.add_edge(source_id, target_id, relation=relation, **properties)
		return True

	def delete_edge(self, source_id: str, target_id: str) -> bool:
		if self.graph.has_edge(source_id, target_id):
			self.graph.remove_edge(source_id, target_id)
			return True
		return False


