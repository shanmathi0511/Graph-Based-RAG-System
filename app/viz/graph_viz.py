from pyvis.network import Network
import networkx as nx


def render_graph_html(graph: nx.DiGraph) -> str:
	net = Network(height="700px", width="100%", directed=True)
	for n, data in graph.nodes(data=True):
		label = str(data.get("label", n))
		title = str(data.get("text", label))
		color = "#6c9" if data.get("type") == "section" else "#9cf"
		net.add_node(n, label=label, title=title, color=color)
	for u, v, data in graph.edges(data=True):
		rel = str(data.get("relation", "related_to"))
		net.add_edge(u, v, label=rel)
	return net.generate_html(name="graph.html")


