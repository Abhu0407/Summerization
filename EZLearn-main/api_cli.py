import argparse
import json
import sys
import os

from project_pipeline.extractors import get_text_from_file
from project_pipeline.preprocess import clean_text, chunk_text
from project_pipeline.embeddings import LocalVectorStore
from project_pipeline.summarizer import load_summarizer, summarize_text
from project_pipeline.rag import load_llm, answer_question, refine_summary_with_ollama


def normalize_text_input(text: str) -> str:
  """
  Removes any lone surrogate characters from Windows clipboard/paste operations.
  """
  if not text:
    return ""
  # Encode/decode with surrogate handling
  sanitized = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
  return sanitized


def ensure_store_for_text(raw_text: str):
  """
  Build a vector store and summaries for arbitrary raw text.
  Returns (file_hash, clean_text, summary, refined_summary).
  """
  text = normalize_text_input(raw_text)

  # We simulate a "virtual file" by hashing the text bytes
  store = LocalVectorStore()
  text_bytes = text.encode("utf-8")
  # Reuse hashing logic but on in-memory bytes
  import hashlib

  hasher = hashlib.sha256()
  hasher.update(text_bytes)
  file_hash = hasher.hexdigest()[:16]

  summary_path = f"{file_hash}_summary.json"

  # Try loading existing index
  if store.load_index(file_hash) and os.path.exists(summary_path):
    with open(summary_path, "r", encoding="utf-8") as f:
      saved = json.load(f)
    return file_hash, saved.get("clean", ""), saved["summary"], saved.get("refined", "")

  clean = clean_text(text)
  chunks = chunk_text(clean, max_chars=2500, overlap=200)

  summarizer = load_summarizer()
  summary = summarize_text(summarizer, clean)
  refined = refine_summary_with_ollama(summary)

  with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(
      {"summary": summary, "refined": refined, "clean": clean},
      f,
      ensure_ascii=False,
      indent=2,
    )

  store.build_index(chunks)
  store.save_index(file_hash)

  return file_hash, clean, summary, refined


def ensure_store_for_file(path: str):
  """
  Build or load vector store and summaries for a PDF/PPTX path.
  Returns (file_hash, clean_text, summary, refined_summary).
  """
  store = LocalVectorStore()
  file_hash = store._hash_file(path)
  summary_path = f"{file_hash}_summary.json"

  if store.load_index(file_hash) and os.path.exists(summary_path):
    with open(summary_path, "r", encoding="utf-8") as f:
      saved = json.load(f)
    clean = saved.get("clean", "")
    return file_hash, clean, saved["summary"], saved.get("refined", "")

  raw_text = get_text_from_file(path)
  clean = clean_text(raw_text)
  chunks = chunk_text(clean, max_chars=2500, overlap=200)

  summarizer = load_summarizer()
  summary = summarize_text(summarizer, clean)
  refined = refine_summary_with_ollama(summary)

  with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(
      {"summary": summary, "refined": refined, "clean": clean},
      f,
      ensure_ascii=False,
      indent=2,
    )

  store.build_index(chunks)
  store.save_index(file_hash)

  return file_hash, clean, summary, refined


def cmd_summarize_text():
  text = sys.stdin.read()
  file_hash, clean, summary, refined = ensure_store_for_text(text)
  print(
    json.dumps(
      {
        "file_hash": file_hash,
        "cleaned_text": clean,
        "summary": summary,
        "refined_summary": refined,
      }
    )
  )


def cmd_summarize_file(path: str):
  file_hash, clean, summary, refined = ensure_store_for_file(path)
  print(
    json.dumps(
      {
        "file_hash": file_hash,
        "cleaned_text": clean,
        "summary": summary,
        "refined_summary": refined,
      }
    )
  )


def cmd_answer_question(file_hash: str):
  # Load vector store and answer a single question from stdin
  question = sys.stdin.read().strip()
  store = LocalVectorStore()
  if not store.load_index(file_hash):
    print(json.dumps({"error": "Vector store not found for given file_hash"}))
    sys.exit(1)

  llm = load_llm()
  retrieved = store.retrieve(question, top_k=3)
  answer = answer_question(llm, retrieved, question)

  print(json.dumps({"answer": answer}))


def main():
  parser = argparse.ArgumentParser(description="EZLearn helper CLI for web backend.")
  subparsers = parser.add_subparsers(dest="command")

  subparsers.add_parser("summarize-text")

  parser_file = subparsers.add_parser("summarize-file")
  parser_file.add_argument("--path", required=True)

  parser_qa = subparsers.add_parser("answer-question")
  parser_qa.add_argument("--file-hash", required=True)

  args = parser.parse_args()

  if args.command == "summarize-text":
    cmd_summarize_text()
  elif args.command == "summarize-file":
    cmd_summarize_file(args.path)
  elif args.command == "answer-question":
    cmd_answer_question(args.file_hash)
  else:
    parser.print_help()
    sys.exit(1)


if __name__ == "__main__":
  main()


