## Graph-Based RAG System with Editable Knowledge

Run locally:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Key endpoints:
- POST `/upload` (multipart file `file`: PDF) → builds graph and index
- POST `/query` (json: `{ "query": "..." }` or `{ "document": "path.pdf", "query": "..." }`) → RAG answer
- GET `/graph` → interactive HTML graph
- POST `/graph/node` (json modify/delete) → update node, re-index
- POST `/graph/edge` (json add/delete) → update edge, re-index

User modification example:

```json
{
  "action": "modify",
  "node_id": "Policy_Section_5.1",
  "new_details": "Updated requirements include risk-based assessment and periodic reviews."
}
```


