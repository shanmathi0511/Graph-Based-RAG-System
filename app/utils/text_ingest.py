import pdfplumber
from typing import List
import re


def extract_text_from_pdf(path: str) -> str:
	text_parts: List[str] = []
	with pdfplumber.open(path) as pdf:
		for page in pdf.pages:
			page_text = page.extract_text() or ""
			text_parts.append(page_text)
	return "\n".join(text_parts)


def normalize_whitespace(text: str) -> str:
	text = text.replace("\r", " ")
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def split_text_into_chunks(text: str, max_tokens: int = 800) -> List[str]:
	# Simple sentence-based chunking heuristic
	text = normalize_whitespace(text)
	sentences = re.split(r"(?<=[.!?])\s+", text)
	chunks: List[str] = []
	current: List[str] = []
	token_count = 0
	for s in sentences:
		s_tokens = len(s.split())
		if token_count + s_tokens > max_tokens and current:
			chunks.append(" ".join(current))
			current = [s]
			token_count = s_tokens
		else:
			current.append(s)
			token_count += s_tokens
	if current:
		chunks.append(" ".join(current))
	return chunks


