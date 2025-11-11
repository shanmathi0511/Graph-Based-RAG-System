from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os

from .utils.text_ingest import extract_text_from_pdf, split_text_into_chunks
from .graph.graph_manager import GraphManager
from .rag.rag_engine import RAGEngine
from .viz.graph_viz import render_graph_html

app = FastAPI(title="Graph-Based RAG System with Editable Knowledge")

# Singletons for simplicity of the assignment scope
graph_manager = GraphManager()
rag_engine = RAGEngine()


class QueryRequest(BaseModel):
	document: Optional[str] = None
	query: str


class ModifyNodeRequest(BaseModel):
	action: str  # "modify" | "delete"
	node_id: str
	new_details: Optional[str] = None
	properties: Optional[Dict[str, Any]] = None


class ModifyEdgeRequest(BaseModel):
	action: str  # "add" | "delete"
	source_id: str
	target_id: str
	relation: Optional[str] = None
	properties: Optional[Dict[str, Any]] = None


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
	if not file.filename.lower().endswith(".pdf"):
		raise HTTPException(status_code=400, detail="Only PDF files are supported for this assignment.")
	content = await file.read()
	tmp_path = os.path.join(os.getcwd(), "uploaded.pdf")
	with open(tmp_path, "wb") as f:
		f.write(content)
	text = extract_text_from_pdf(tmp_path)
	if not text or len(text.strip()) == 0:
		raise HTTPException(status_code=400, detail="No extractable text found in the PDF.")
	# Build graph (entities + relationships)
	graph_manager.build_from_text(text)
	# Build index for RAG
	chunks = split_text_into_chunks(text)
	rag_engine.build_index(chunks, graph_manager)
	return JSONResponse({"status": "ok", "message": "Document uploaded, graph built, and index created."})


@app.post("/query")
async def query_rag(req: QueryRequest):
	if req.document:
		# Optional file path support if already on disk
		if not os.path.exists(req.document):
			raise HTTPException(status_code=404, detail="Document path not found.")
		text = extract_text_from_pdf(req.document) if req.document.lower().endswith(".pdf") else ""
		if text:
			graph_manager.build_from_text(text)
			chunks = split_text_into_chunks(text)
			rag_engine.build_index(chunks, graph_manager)
	answer = rag_engine.answer(req.query)
	return JSONResponse({"answer": answer})


@app.get("/graph")
async def get_graph_html():
	html = render_graph_html(graph_manager.graph)
	return HTMLResponse(content=html)


@app.post("/graph/node")
async def modify_node(req: ModifyNodeRequest):
	if req.action not in ("modify", "delete"):
		raise HTTPException(status_code=400, detail="Invalid action. Use 'modify' or 'delete'.")
	if req.action == "modify":
		updated = graph_manager.modify_node(req.node_id, req.new_details, req.properties or {})
		if not updated:
			raise HTTPException(status_code=404, detail="Node not found.")
		# Re-index after updates
		rag_engine.reindex_after_graph_update(graph_manager)
		return JSONResponse({"modified_node": req.node_id, "graph_status": "Node updated successfully and re-indexed"})
	elif req.action == "delete":
		deleted = graph_manager.delete_node(req.node_id)
		if not deleted:
			raise HTTPException(status_code=404, detail="Node not found.")
		rag_engine.reindex_after_graph_update(graph_manager)
		return JSONResponse({"deleted_node": req.node_id, "graph_status": "Node deleted successfully and re-indexed"})


@app.post("/graph/edge")
async def modify_edge(req: ModifyEdgeRequest):
	if req.action not in ("add", "delete"):
		raise HTTPException(status_code=400, detail="Invalid action. Use 'add' or 'delete'.")
	if req.action == "add":
		added = graph_manager.add_edge(req.source_id, req.target_id, req.relation or "related_to", req.properties or {})
		if not added:
			raise HTTPException(status_code=400, detail="Failed to add edge (ensure nodes exist).")
		rag_engine.reindex_after_graph_update(graph_manager)
		return JSONResponse({"edge": [req.source_id, req.target_id], "graph_status": "Edge added and re-indexed"})
	elif req.action == "delete":
		deleted = graph_manager.delete_edge(req.source_id, req.target_id)
		if not deleted:
			raise HTTPException(status_code=404, detail="Edge not found.")
		rag_engine.reindex_after_graph_update(graph_manager)
		return JSONResponse({"edge": [req.source_id, req.target_id], "graph_status": "Edge deleted and re-indexed"})


@app.get("/")
async def root():
	return {"message": "Graph-Based RAG System is running. Use /upload to ingest and /query to ask."}


