# -*- coding: utf-8 -*-
"""
04_run_mcq_evaluation.py

Run MCQ evaluation with no-RAG or RAG-based pipelines.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


# ============================================================
# Basic utilities
# ============================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_text(x: Any) -> str:
    text = "" if x is None else str(x)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("　", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except Exception:
                print(f"Warning: cannot parse line {line_no} in {path}")

    return rows


def load_existing_question_ids(path: Path) -> Set[str]:
    return {
        str(r.get("question_id", "")).strip()
        for r in read_jsonl(path)
        if str(r.get("question_id", "")).strip()
    }


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return vectors / norms


def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series

    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes", "y", "t"]
    )


def safe_str(x: Any) -> str:
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    return str(x)


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if pd.isna(x):
            return default
        return int(x)
    except Exception:
        return default


def safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if x is None or pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def truncate_text(text: Any, max_chars: int) -> Tuple[str, bool]:
    text = clean_text(text)

    if max_chars is None or max_chars <= 0:
        return text, False

    if len(text) <= max_chars:
        return text, False

    return text[:max_chars].rstrip() + "...", True


# ============================================================
# Question loading
# ============================================================

def normalize_question_record(obj: Dict[str, Any], line_no: int) -> Dict[str, Any]:
    record = dict(obj)

    if not str(record.get("question_id", "")).strip():
        record["question_id"] = f"Q{line_no:04d}"

    record["question_id"] = clean_text(record.get("question_id"))
    record["question"] = clean_text(record.get("question"))
    record["chapter"] = clean_text(record.get("chapter"))
    record["question_focus"] = clean_text(record.get("question_focus"))

    gold = record.get("gold_answer", record.get("answer", ""))
    record["gold_answer"] = clean_text(gold).upper()

    options = record.get("options", {})
    if not isinstance(options, dict):
        options = {}

    cleaned_options: Dict[str, str] = {}
    for key, value in options.items():
        k = clean_text(key).upper()
        v = clean_text(value)
        cleaned_options[k] = v

    record["options"] = cleaned_options
    record["_input_line_no"] = line_no

    return record


def load_questions(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")

    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)
            records.append(normalize_question_record(obj, line_no))

    seen: Set[str] = set()
    duplicates: List[str] = []

    for r in records:
        qid = r["question_id"]
        if qid in seen:
            duplicates.append(qid)
        seen.add(qid)

    if duplicates:
        raise ValueError(f"Duplicate question_id found: {duplicates[:10]}")

    return records


def format_options(options: Dict[str, str]) -> str:
    return "\n".join(
        f"{key}. {options[key]}"
        for key in sorted(options.keys())
    )


def valid_option_letters(options: Dict[str, str]) -> List[str]:
    return sorted(
        key for key in options.keys()
        if re.fullmatch(r"[A-Z]", key)
    )


def build_retrieval_query(item: Dict[str, Any]) -> str:
    return (
        f"{item.get('question', '')}\n"
        f"{format_options(item.get('options', {}))}"
    ).strip()


# ============================================================
# LLM client and prompts
# ============================================================

def make_client() -> Tuple[OpenAI, str]:
    load_dotenv()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()

    if not api_key:
        raise EnvironmentError("LLM_API_KEY is missing. Please check .env.")

    if not model:
        raise EnvironmentError("LLM_MODEL is missing. Please check .env.")

    if base_url:
        client = OpenAI(api_key=api_key, base_url=base_url)
    else:
        client = OpenAI(api_key=api_key)

    return client, model


NO_RAG_SYSTEM_PROMPT = """
You are a domain-specific question-answering assistant.

Task:
Answer the following single-choice question.

Rules:
1. Choose exactly one option from the provided option letters.
2. If uncertain, choose the most likely option.
3. Output strict JSON only.
4. Do not output Markdown or extra text.

Output JSON format:
{
  "answer": "A",
  "confidence": 0.0,
  "reason": "brief reason"
}
""".strip()


RAG_SYSTEM_PROMPT = """
You are a domain-specific question-answering assistant.

Task:
Answer the following single-choice question using the retrieved evidence when relevant.

Rules:
1. Choose exactly one option from the provided option letters.
2. Use retrieved evidence preferentially when it is relevant.
3. If evidence is insufficient, choose the most likely option.
4. Output strict JSON only.
5. Do not output Markdown or extra text.

Output JSON format:
{
  "answer": "A",
  "confidence": 0.0,
  "reason": "brief reason"
}
""".strip()


def build_no_rag_prompt(item: Dict[str, Any]) -> str:
    options_text = format_options(item["options"])
    letters = ", ".join(valid_option_letters(item["options"]))

    return f"""
Question ID: {item.get("question_id")}

Question:
{item.get("question")}

Options:
{options_text}

Allowed option letters: {letters}

Please answer with strict JSON only.
""".strip()


def build_rag_prompt(item: Dict[str, Any], evidence: List[Dict[str, Any]]) -> str:
    options_text = format_options(item["options"])
    letters = ", ".join(valid_option_letters(item["options"]))

    evidence_blocks: List[str] = []

    for i, ev in enumerate(evidence, start=1):
        score = ev.get("score")
        score_text = "NA" if score is None else f"{float(score):.4f}"

        evidence_blocks.append(
            f"[Evidence {i}]\n"
            f"Retrieval type: {ev.get('retrieval_type', '')}\n"
            f"Source: {ev.get('source_name', '')}\n"
            f"Title path: {ev.get('title_path', '')}\n"
            f"Retrieval score: {score_text}\n"
            f"Content:\n{ev.get('content', '')}"
        )

    evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "No retrieved evidence."

    return f"""
Question ID: {item.get("question_id")}

Question:
{item.get("question")}

Options:
{options_text}

Allowed option letters: {letters}

Retrieved evidence:
{evidence_text}

Please answer with strict JSON only.
""".strip()


def extract_json_object(text: Optional[str]) -> Dict[str, Any]:
    if text is None:
        raise ValueError("Model returned empty content.")

    text = text.strip()

    if not text:
        raise ValueError("Model returned empty content.")

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    answer_match = re.search(
        r'["\']?answer["\']?\s*:\s*["\']?([A-Z])["\']?',
        text,
        flags=re.IGNORECASE,
    )

    if answer_match:
        return {
            "answer": answer_match.group(1).upper(),
            "confidence": 0.0,
            "reason": "Recovered from non-strict JSON output.",
        }

    raise ValueError(f"No JSON object found in model output: {text[:300]}")


def normalize_model_answer(raw: Dict[str, Any], options: Dict[str, str]) -> Dict[str, Any]:
    allowed = set(valid_option_letters(options))
    answer_raw = clean_text(raw.get("answer", "")).upper()

    match = re.search(r"\b([A-Z])\b", answer_raw)
    pred = match.group(1) if match else ""

    try:
        confidence = float(raw.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))
    reason = clean_text(raw.get("reason", "")) or "No reason provided."

    return {
        "predicted_answer": pred,
        "prediction_valid": pred in allowed,
        "prediction_confidence": confidence,
        "prediction_reason": reason,
    }


def call_llm_once(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    timeout_seconds: int,
    save_prompts: bool,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 1024,
        "timeout": timeout_seconds,
    }

    try:
        kwargs["response_format"] = {"type": "json_object"}
    except Exception:
        pass

    response = client.chat.completions.create(**kwargs)

    finish_reason = response.choices[0].finish_reason
    content = response.choices[0].message.content

    raw_obj = extract_json_object(content)

    usage_dict = None
    usage = getattr(response, "usage", None)

    if usage is not None:
        try:
            usage_dict = usage.model_dump()
        except Exception:
            usage_dict = str(usage)

    return {
        "raw_model_output": raw_obj,
        "raw_response_text": content,
        "api_usage": usage_dict,
        "finish_reason": finish_reason,
        "system_prompt": system_prompt if save_prompts else None,
        "user_prompt": user_prompt if save_prompts else None,
    }


def call_llm_with_retry(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_retries: int,
    timeout_seconds: int,
    question_id: str,
    save_prompts: bool,
) -> Dict[str, Any]:
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            return call_llm_once(
                client=client,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                save_prompts=save_prompts,
            )

        except KeyboardInterrupt:
            raise

        except Exception as e:
            last_error = e

            if attempt >= max_retries:
                break

            sleep_seconds = min(90, (2 ** attempt) + random.uniform(0, 2.0))
            print(
                f"\nAPI retry {attempt}/{max_retries} for {question_id}. "
                f"Error: {repr(e)}. Sleep {sleep_seconds:.1f}s."
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(
        f"LLM call failed after {max_retries} retries for {question_id}: {repr(last_error)}"
    )


# ============================================================
# Retriever
# ============================================================

class LocalRetriever:
    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        all_nodes_path: Path,
        embedding_model_name: str = "BAAI/bge-m3",
        use_fp16: bool = False,
        max_evidence_chars: int = 700,
        quiet_retrieval: bool = True,
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        reranker_device: str = "cpu",
        reranker_batch_size: int = 8,
        reranker_max_length: int = 512,
        reranker_max_candidate_chars: int = 1000,
        reranker_normalize: bool = True,
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.all_nodes_path = all_nodes_path
        self.embedding_model_name = embedding_model_name
        self.use_fp16 = use_fp16
        self.max_evidence_chars = max_evidence_chars
        self.quiet_retrieval = quiet_retrieval

        self.reranker_model_name = reranker_model_name
        self.reranker_device = reranker_device
        self.reranker_batch_size = reranker_batch_size
        self.reranker_max_length = reranker_max_length
        self.reranker_max_candidate_chars = reranker_max_candidate_chars
        self.reranker_normalize = reranker_normalize
        self.reranker: Optional[Dict[str, Any]] = None

        self.index = self._load_index()
        self.metadata = self._load_metadata()
        self.all_nodes = self._load_all_nodes()
        self.embedding_model = self._load_embedding_model()

    def _load_index(self) -> faiss.Index:
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        index = faiss.read_index(str(self.index_path))
        print(f"Loaded FAISS index: {self.index_path}")
        print(f"Index ntotal: {index.ntotal}")

        return index

    def _load_metadata(self) -> pd.DataFrame:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        df = pd.read_csv(self.metadata_path)

        if "faiss_id" not in df.columns:
            raise ValueError("metadata CSV must contain faiss_id column.")

        df["faiss_id"] = df["faiss_id"].astype(int)
        df = df.set_index("faiss_id", drop=False)

        print(f"Loaded metadata rows: {len(df)}")

        return df

    def _load_all_nodes(self) -> pd.DataFrame:
        if not self.all_nodes_path.exists():
            raise FileNotFoundError(f"All nodes file not found: {self.all_nodes_path}")

        df = pd.read_csv(self.all_nodes_path)

        if "is_indexable" in df.columns:
            df["is_indexable_bool"] = parse_bool_series(df["is_indexable"])
        else:
            df["is_indexable_bool"] = False

        print(f"Loaded all nodes rows: {len(df)}")

        return df

    def _load_embedding_model(self) -> Any:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as e:
            raise ImportError(
                "FlagEmbedding is not installed. Please install it with:\n"
                "pip install FlagEmbedding"
            ) from e

        print(f"Loading embedding model: {self.embedding_model_name}")

        return BGEM3FlagModel(
            self.embedding_model_name,
            use_fp16=self.use_fp16,
        )

    def _load_reranker(self) -> Dict[str, Any]:
        if self.reranker is not None:
            return self.reranker

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        device = self._choose_reranker_device(self.reranker_device)

        print(f"Loading reranker model: {self.reranker_model_name}")
        print(f"Reranker device: {device}")

        tokenizer = AutoTokenizer.from_pretrained(self.reranker_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.reranker_model_name)

        model.to(device)
        model.eval()

        self.reranker = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "torch": torch,
        }

        return self.reranker

    @staticmethod
    def _choose_reranker_device(requested_device: str) -> str:
        import torch

        requested_device = (requested_device or "cpu").lower()

        if requested_device == "cuda" and torch.cuda.is_available():
            return "cuda"

        if requested_device == "mps" and torch.backends.mps.is_available():
            return "mps"

        return "cpu"

    def encode_query(self, query: str) -> np.ndarray:
        query = clean_text(query)

        encode_kwargs = {
            "batch_size": 1,
            "max_length": 8192,
            "return_dense": True,
            "return_sparse": False,
            "return_colbert_vecs": False,
        }

        if self.quiet_retrieval:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                output = self.embedding_model.encode([query], **encode_kwargs)
        else:
            output = self.embedding_model.encode([query], **encode_kwargs)

        q = np.asarray(output["dense_vecs"], dtype=np.float32)
        q = l2_normalize(q).astype(np.float32)

        return q

    def search(
        self,
        query: str,
        top_k: int,
        candidate_top_k: int,
        threshold: Optional[float],
        retrieval_mode: str,
        failed_retrieval_policy: str,
        section_max_chars: int,
        section_max_siblings: int,
        section_dedup_by_parent: bool,
        section_include_parent_heading: bool,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if candidate_top_k < top_k:
            candidate_top_k = top_k

        raw_results = self._faiss_search(
            query=query,
            candidate_top_k=candidate_top_k,
            threshold=threshold,
        )

        top1_score = raw_results[0]["score"] if raw_results else None

        if threshold is None:
            retrieval_failed = False
            candidates = raw_results
        else:
            above = [r for r in raw_results if r["above_threshold"]]
            retrieval_failed = len(above) == 0

            if retrieval_failed:
                if failed_retrieval_policy == "top1_fallback" and raw_results:
                    candidates = raw_results[:1]
                    candidates[0]["below_threshold_fallback"] = True
                elif failed_retrieval_policy == "no_evidence":
                    candidates = []
                else:
                    raise ValueError("Invalid failed_retrieval_policy.")
            else:
                candidates = above

        if retrieval_mode in {"plain", "flat"}:
            selected = candidates[:top_k]

        elif retrieval_mode == "section":
            seed_nodes = candidates[:top_k]
            selected = self.add_section_context(
                evidence=seed_nodes,
                max_sections=top_k,
                max_section_chars=section_max_chars,
                max_siblings=section_max_siblings,
                dedup_by_parent=section_dedup_by_parent,
                include_parent_heading=section_include_parent_heading,
            )

        elif retrieval_mode == "rerank_section":
            seed_nodes = self.rerank_candidates(
                query=query,
                candidates=candidates,
                top_k=top_k,
            )
            selected = self.add_section_context(
                evidence=seed_nodes,
                max_sections=top_k,
                max_section_chars=section_max_chars,
                max_siblings=section_max_siblings,
                dedup_by_parent=section_dedup_by_parent,
                include_parent_heading=section_include_parent_heading,
            )

        else:
            raise ValueError("retrieval_mode must be one of: plain, flat, section, rerank_section")

        info = {
            "query": query,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "candidate_top_k": candidate_top_k,
            "threshold": threshold,
            "failed_retrieval_policy": failed_retrieval_policy,
            "top1_score": top1_score,
            "n_candidates": len(raw_results),
            "n_above_threshold": sum(1 for r in raw_results if r.get("above_threshold")),
            "retrieval_failed": bool(retrieval_failed),
            "n_evidence_used": len(selected),
            "candidate_scores": [r["score"] for r in raw_results],
            "candidate_node_ids": [r["node_id"] for r in raw_results],
        }

        if retrieval_mode == "rerank_section":
            info["reranker_model_name"] = self.reranker_model_name
            info["reranker_batch_size"] = self.reranker_batch_size
            info["reranker_max_length"] = self.reranker_max_length
            info["reranker_max_candidate_chars"] = self.reranker_max_candidate_chars
            info["reranker_normalize"] = self.reranker_normalize

        return selected, info

    def _faiss_search(
        self,
        query: str,
        candidate_top_k: int,
        threshold: Optional[float],
    ) -> List[Dict[str, Any]]:
        q = self.encode_query(query)
        scores, ids = self.index.search(q, candidate_top_k)

        raw_results: List[Dict[str, Any]] = []

        for rank, (score, faiss_id) in enumerate(zip(scores[0], ids[0]), start=1):
            faiss_id = int(faiss_id)

            if faiss_id < 0:
                continue

            if faiss_id not in self.metadata.index:
                continue

            row = self.metadata.loc[faiss_id]

            content = clean_text(row.get("content", ""))
            content_full_length = len(content)
            content, _ = truncate_text(content, self.max_evidence_chars)

            score = float(score)

            raw_results.append(
                {
                    "rank": rank,
                    "faiss_id": faiss_id,
                    "score": score,
                    "above_threshold": True if threshold is None else score >= threshold,
                    "node_id": clean_text(row.get("node_id", "")),
                    "source_id": clean_text(row.get("source_id", "")),
                    "source_name": clean_text(row.get("source_name", "")),
                    "title": clean_text(row.get("title", "")),
                    "title_path": clean_text(row.get("title_path", "")),
                    "parent_id": clean_text(row.get("parent_id", "")),
                    "content": content,
                    "content_full_length": content_full_length,
                    "retrieval_type": "faiss",
                }
            )

        return raw_results

    def add_section_context(
        self,
        evidence: List[Dict[str, Any]],
        max_sections: int,
        max_section_chars: int,
        max_siblings: int,
        dedup_by_parent: bool,
        include_parent_heading: bool,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        seen_section_keys: Set[str] = set()

        for ev in evidence:
            if len(results) >= max_sections:
                break

            seed_node_id = clean_text(ev.get("node_id", ""))
            parent_id = clean_text(ev.get("parent_id", ""))

            if not seed_node_id:
                continue

            if not parent_id:
                fallback = dict(ev)
                fallback["retrieval_type"] = "section_fallback_no_parent"
                fallback["seed_node_id"] = seed_node_id
                fallback["section_parent_id"] = ""
                fallback["section_expanded_node_ids"] = [seed_node_id]
                fallback["section_expanded_node_count"] = 1
                results.append(fallback)
                continue

            section_key = parent_id if dedup_by_parent else f"{parent_id}::{seed_node_id}"

            if section_key in seen_section_keys:
                continue

            seen_section_keys.add(section_key)

            section_ev = self.build_section_package(
                seed_ev=ev,
                seed_node_id=seed_node_id,
                parent_id=parent_id,
                max_section_chars=max_section_chars,
                max_siblings=max_siblings,
                include_parent_heading=include_parent_heading,
            )

            results.append(section_ev)

        return results

    def build_section_package(
        self,
        seed_ev: Dict[str, Any],
        seed_node_id: str,
        parent_id: str,
        max_section_chars: int,
        max_siblings: int,
        include_parent_heading: bool,
    ) -> Dict[str, Any]:
        all_nodes = self.all_nodes.copy()
        all_nodes["node_id_str"] = all_nodes["node_id"].astype(str)
        all_nodes["parent_id_str"] = all_nodes["parent_id"].astype(str)

        parent_rows = all_nodes[all_nodes["node_id_str"] == parent_id]
        sibling_rows = all_nodes[all_nodes["parent_id_str"] == parent_id].copy()

        if "is_indexable_bool" in sibling_rows.columns:
            sibling_rows = sibling_rows[sibling_rows["is_indexable_bool"]].copy()

        if "content" in sibling_rows.columns:
            sibling_rows = sibling_rows[
                sibling_rows["content"].apply(lambda x: len(clean_text(x)) > 0)
            ].copy()

        if sibling_rows.empty:
            fallback = dict(seed_ev)
            fallback["retrieval_type"] = "section_fallback_no_siblings"
            fallback["seed_node_id"] = seed_node_id
            fallback["section_parent_id"] = parent_id
            fallback["section_expanded_node_ids"] = [seed_node_id]
            fallback["section_expanded_node_count"] = 1
            return fallback

        sibling_rows = sibling_rows.sort_index()
        sibling_rows = self.select_sibling_window(
            sibling_rows=sibling_rows,
            seed_node_id=seed_node_id,
            max_siblings=max_siblings,
        )

        parent_title_path = ""
        parent_title = ""
        parent_content = ""

        if not parent_rows.empty:
            p = parent_rows.iloc[0]
            parent_title_path = clean_text(p.get("title_path", ""))
            parent_title = clean_text(p.get("title", ""))
            parent_content = clean_text(p.get("content", ""))

        section_lines: List[str] = []

        if include_parent_heading:
            if parent_title_path:
                section_lines.append(f"Section title path: {parent_title_path}")
            elif parent_title:
                section_lines.append(f"Section title: {parent_title}")

            if parent_content:
                section_lines.append("")
                section_lines.append(parent_content)

        expanded_node_ids: List[str] = []
        seed_included = False

        for _, row in sibling_rows.iterrows():
            node_id = clean_text(row.get("node_id", ""))
            title = clean_text(row.get("title", ""))
            title_path = clean_text(row.get("title_path", ""))
            content = clean_text(row.get("content", ""))

            if not node_id or not content:
                continue

            expanded_node_ids.append(node_id)

            if node_id == seed_node_id:
                seed_included = True

            marker = " [RETRIEVED NODE]" if node_id == seed_node_id else ""

            section_lines.append("")
            section_lines.append(f"### {title or title_path or node_id}{marker}")
            section_lines.append(content)

        if not seed_included:
            seed_content = clean_text(seed_ev.get("content", ""))
            if seed_content:
                expanded_node_ids.append(seed_node_id)
                section_lines.append("")
                section_lines.append(f"### {clean_text(seed_ev.get('title', seed_node_id))} [RETRIEVED NODE]")
                section_lines.append(seed_content)

        section_text = "\n".join(section_lines).strip()
        full_len = len(section_text)
        section_text, was_truncated = truncate_text(section_text, max_section_chars)

        return {
            "rank": seed_ev.get("rank"),
            "faiss_id": seed_ev.get("faiss_id"),
            "score": seed_ev.get("score"),
            "above_threshold": seed_ev.get("above_threshold"),
            "node_id": seed_node_id,
            "seed_node_id": seed_node_id,
            "source_id": clean_text(seed_ev.get("source_id", "")),
            "source_name": clean_text(seed_ev.get("source_name", "")),
            "title": parent_title or clean_text(seed_ev.get("title", "")),
            "title_path": parent_title_path or clean_text(seed_ev.get("title_path", "")),
            "parent_id": parent_id,
            "section_parent_id": parent_id,
            "section_expanded_node_ids": expanded_node_ids,
            "section_expanded_node_count": len(expanded_node_ids),
            "section_truncated": was_truncated,
            "content": section_text,
            "content_full_length": full_len,
            "retrieval_type": "section_expansion",
        }

    @staticmethod
    def select_sibling_window(
        sibling_rows: pd.DataFrame,
        seed_node_id: str,
        max_siblings: int,
    ) -> pd.DataFrame:
        if max_siblings is None or max_siblings <= 0:
            return sibling_rows

        if len(sibling_rows) <= max_siblings:
            return sibling_rows

        node_ids = sibling_rows["node_id"].astype(str).tolist()

        if seed_node_id not in node_ids:
            return sibling_rows.head(max_siblings)

        seed_pos = node_ids.index(seed_node_id)
        half = max_siblings // 2

        start = max(0, seed_pos - half)
        end = start + max_siblings

        if end > len(sibling_rows):
            end = len(sibling_rows)
            start = max(0, end - max_siblings)

        return sibling_rows.iloc[start:end].copy()

    def build_rerank_passage(self, ev: Dict[str, Any]) -> str:
        passage = (
            f"Source: {clean_text(ev.get('source_name', ''))}\n"
            f"Title path: {clean_text(ev.get('title_path', ''))}\n"
            f"Content:\n{clean_text(ev.get('content', ''))}"
        )

        return truncate_text(passage, self.reranker_max_candidate_chars)[0]

    @staticmethod
    def _extract_scores_from_logits(logits: Any) -> List[float]:
        if logits.ndim == 1:
            scores = logits
        elif logits.ndim == 2:
            scores = logits[:, 0] if logits.shape[1] == 1 else logits[:, -1]
        else:
            scores = logits.view(logits.shape[0], -1)[:, 0]

        return scores.detach().float().cpu().numpy().tolist()

    @staticmethod
    def _sigmoid_stable(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)

        z = math.exp(x)
        return z / (1.0 + z)

    def compute_rerank_scores(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
    ) -> List[float]:
        if not candidates:
            return []

        reranker = self._load_reranker()
        tokenizer = reranker["tokenizer"]
        model = reranker["model"]
        device = reranker["device"]
        torch = reranker["torch"]

        query_texts = [query for _ in candidates]
        passage_texts = [self.build_rerank_passage(ev) for ev in candidates]

        all_scores: List[float] = []
        batch_size = max(1, int(self.reranker_batch_size))

        for start in range(0, len(candidates), batch_size):
            batch_queries = query_texts[start:start + batch_size]
            batch_passages = passage_texts[start:start + batch_size]

            features = tokenizer(
                batch_queries,
                batch_passages,
                padding=True,
                truncation=True,
                max_length=self.reranker_max_length,
                return_tensors="pt",
            )

            features = {k: v.to(device) for k, v in features.items()}

            with torch.no_grad():
                outputs = model(**features)
                raw_scores = self._extract_scores_from_logits(outputs.logits)

            if self.reranker_normalize:
                batch_scores = [float(self._sigmoid_stable(float(s))) for s in raw_scores]
            else:
                batch_scores = [float(s) for s in raw_scores]

            all_scores.extend(batch_scores)

        return all_scores

    def rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        scores = self.compute_rerank_scores(query, candidates)

        reranked: List[Dict[str, Any]] = []

        for ev, rerank_score in zip(candidates, scores):
            new_ev = dict(ev)
            new_ev["original_faiss_rank"] = ev.get("rank")
            new_ev["original_faiss_score"] = ev.get("score")
            new_ev["rerank_score"] = float(rerank_score)
            new_ev["retrieval_type"] = "faiss_reranked_seed"
            reranked.append(new_ev)

        reranked = sorted(
            reranked,
            key=lambda x: safe_float(x.get("rerank_score"), -1e9),
            reverse=True,
        )

        selected = []

        for new_rank, ev in enumerate(reranked[:top_k], start=1):
            new_ev = dict(ev)
            new_ev["rank"] = new_rank
            new_ev["rerank_rank"] = new_rank
            selected.append(new_ev)

        return selected


# ============================================================
# Metrics and summaries
# ============================================================

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0

    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) / n) + (z ** 2 / (4 * n ** 2))) / denom

    return max(0.0, center - margin), min(1.0, center + margin)


def summarize_token_usage(df: pd.DataFrame) -> Dict[str, Any]:
    if "_api_usage" not in df.columns:
        return {}

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    n_usage = 0

    for x in df["_api_usage"]:
        if not isinstance(x, dict):
            continue

        n_usage += 1
        prompt_tokens += int(x.get("prompt_tokens") or 0)
        completion_tokens += int(x.get("completion_tokens") or 0)
        total_tokens += int(x.get("total_tokens") or 0)

    return {
        "n_usage_records": n_usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def compute_summary(df: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    if df.empty:
        return {
            "config": config,
            "n": 0,
            "correct": 0,
            "accuracy": 0.0,
            "accuracy_ci95": [0.0, 0.0],
        }

    df = df.copy()
    df["is_correct"] = df["is_correct"].astype(bool)

    n = len(df)
    correct = int(df["is_correct"].sum())
    acc = correct / n
    ci_low, ci_high = wilson_ci(correct, n)

    summary: Dict[str, Any] = {
        "config": config,
        "n": int(n),
        "correct": int(correct),
        "accuracy": round(acc, 6),
        "accuracy_ci95": [round(ci_low, 6), round(ci_high, 6)],
        "invalid_prediction_count": int((~df["prediction_valid"].astype(bool)).sum())
        if "prediction_valid" in df.columns else None,
        "token_usage": summarize_token_usage(df),
    }

    if "retrieval_failed" in df.columns:
        retrieval_failed = df["retrieval_failed"].fillna(False).astype(bool)
        summary["retrieval_failed_count"] = int(retrieval_failed.sum())
        summary["retrieval_failed_rate"] = round(float(retrieval_failed.mean()), 6)

    if "top1_score" in df.columns:
        scores = pd.to_numeric(df["top1_score"], errors="coerce").dropna()
        if len(scores) > 0:
            summary["top1_score_mean"] = round(float(scores.mean()), 6)
            summary["top1_score_median"] = round(float(scores.median()), 6)
            summary["top1_score_min"] = round(float(scores.min()), 6)
            summary["top1_score_max"] = round(float(scores.max()), 6)

    if "n_evidence_used" in df.columns:
        n_ev = pd.to_numeric(df["n_evidence_used"], errors="coerce").dropna()
        if len(n_ev) > 0:
            summary["n_evidence_used_mean"] = round(float(n_ev.mean()), 6)
            summary["n_evidence_used_median"] = round(float(n_ev.median()), 6)

    if "gold_answer" in df.columns and "predicted_answer" in df.columns:
        confusion = pd.crosstab(df["gold_answer"], df["predicted_answer"])
        summary["confusion_matrix"] = confusion.to_dict()

    return summary


# ============================================================
# Output files
# ============================================================

def save_predictions_csv(predictions_path: Path, csv_path: Path) -> pd.DataFrame:
    rows = read_jsonl(predictions_path)
    df = pd.DataFrame(rows)

    if df.empty:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return df

    csv_df = df.copy()

    for col in [
        "options",
        "retrieved_evidence",
        "retrieval_info",
        "_raw_model_output",
        "_api_usage",
    ]:
        if col in csv_df.columns:
            csv_df[col] = csv_df[col].apply(
                lambda x: json.dumps(x, ensure_ascii=False)
                if isinstance(x, (dict, list))
                else x
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return df


def save_wrong_answers_csv(df: pd.DataFrame, wrong_path: Path) -> None:
    if df.empty or "is_correct" not in df.columns:
        pd.DataFrame().to_csv(wrong_path, index=False, encoding="utf-8-sig")
        return

    wrong_df = df[~df["is_correct"].astype(bool)].copy()

    for col in [
        "options",
        "retrieved_evidence",
        "retrieval_info",
        "_raw_model_output",
        "_api_usage",
    ]:
        if col in wrong_df.columns:
            wrong_df[col] = wrong_df[col].apply(
                lambda x: json.dumps(x, ensure_ascii=False)
                if isinstance(x, (dict, list))
                else x
            )

    wrong_path.parent.mkdir(parents=True, exist_ok=True)
    wrong_df.to_csv(wrong_path, index=False, encoding="utf-8-sig")


def write_summary_report(summary: Dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)

    config = summary.get("config", {})

    lines = [
        "# MCQ Evaluation Summary",
        "",
        f"- Generated at: {now_iso()}",
        f"- Run name: `{config.get('run_name')}`",
        f"- Mode: `{config.get('mode')}`",
        f"- Retrieval mode: `{config.get('retrieval_mode')}`",
        f"- Model: `{config.get('model')}`",
        f"- Temperature: {config.get('temperature')}",
        f"- Top-k: {config.get('top_k')}",
        f"- Candidate top-k: {config.get('candidate_top_k')}",
        f"- Threshold: {config.get('threshold')}",
        "",
        "## Overall Accuracy",
        "",
        "| n | correct | accuracy | 95% CI | invalid predictions |",
        "|---:|---:|---:|---:|---:|",
        (
            f"| {summary.get('n')} | {summary.get('correct')} | "
            f"{summary.get('accuracy'):.4f} | "
            f"{summary.get('accuracy_ci95')[0]:.4f}–{summary.get('accuracy_ci95')[1]:.4f} | "
            f"{summary.get('invalid_prediction_count')} |"
        ),
        "",
    ]

    if "retrieval_failed_count" in summary:
        lines.extend(
            [
                "## Retrieval Summary",
                "",
                f"- Retrieval failed count: {summary.get('retrieval_failed_count')}",
                f"- Retrieval failed rate: {summary.get('retrieval_failed_rate')}",
                f"- Mean top-1 score: {summary.get('top1_score_mean')}",
                f"- Median top-1 score: {summary.get('top1_score_median')}",
                f"- Mean evidence used: {summary.get('n_evidence_used_mean')}",
                f"- Median evidence used: {summary.get('n_evidence_used_median')}",
                "",
            ]
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_output_paths(args: argparse.Namespace, run_name: str) -> Dict[str, Path]:
    output_dir = Path(args.output_dir) / run_name
    ensure_dir(output_dir)

    return {
        "output_dir": output_dir,
        "config": output_dir / "config.json",
        "predictions_jsonl": output_dir / "predictions.jsonl",
        "predictions_csv": output_dir / "predictions.csv",
        "wrong_answers_csv": output_dir / "wrong_answers.csv",
        "failures_jsonl": output_dir / "failures.jsonl",
        "retrieval_log_jsonl": output_dir / "retrieval_log.jsonl",
        "summary_json": output_dir / "summary.json",
        "summary_report": output_dir / "summary_report.md",
    }


def make_default_run_name(args: argparse.Namespace) -> str:
    input_stem = Path(args.input_path).stem
    temp_text = str(args.temperature).replace(".", "p")
    th_text = "none" if args.threshold is None else str(args.threshold).replace(".", "p")

    if args.mode == "no_rag":
        return f"{input_stem}_no_rag_temp{temp_text}"

    return (
        f"{input_stem}_{args.retrieval_mode}_"
        f"top{args.top_k}_cand{args.candidate_top_k}_"
        f"th{th_text}_temp{temp_text}"
    )


def remove_existing_outputs(paths: Dict[str, Path]) -> None:
    for key, path in paths.items():
        if key == "output_dir":
            continue
        if path.exists():
            path.unlink()


# ============================================================
# Evaluation loop
# ============================================================

def evaluate(args: argparse.Namespace) -> None:
    client, model = make_client()

    run_name = args.run_name or make_default_run_name(args)
    paths = prepare_output_paths(args, run_name)

    if args.force:
        remove_existing_outputs(paths)

    config = {
        "run_name": run_name,
        "mode": args.mode,
        "retrieval_mode": args.retrieval_mode if args.mode == "rag" else None,
        "input_path": args.input_path,
        "output_dir": str(paths["output_dir"]),
        "model": model,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "candidate_top_k": args.candidate_top_k,
        "threshold": args.threshold,
        "failed_retrieval_policy": args.failed_retrieval_policy,
        "index_path": args.index_path,
        "metadata_path": args.metadata_path,
        "all_nodes_path": args.all_nodes_path,
        "embedding_model_name": args.embedding_model_name,
        "max_evidence_chars": args.max_evidence_chars,
        "section_max_chars": args.section_max_chars,
        "section_max_siblings": args.section_max_siblings,
        "section_dedup_by_parent": not args.no_dedup_by_parent,
        "section_include_parent_heading": not args.no_parent_heading,
        "reranker_model_name": args.reranker_model_name,
        "reranker_batch_size": args.reranker_batch_size,
        "reranker_max_length": args.reranker_max_length,
        "reranker_max_candidate_chars": args.reranker_max_candidate_chars,
        "reranker_normalize": not args.no_reranker_normalize,
        "created_at": now_iso(),
    }

    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Run name:", run_name)
    print("Mode:", args.mode)
    print("Retrieval mode:", config["retrieval_mode"])
    print("Input:", args.input_path)
    print("Output dir:", paths["output_dir"])
    print("Model:", model)
    print("Temperature:", args.temperature)

    questions = load_questions(Path(args.input_path))
    print(f"Loaded questions: {len(questions)}")

    existing_ids = load_existing_question_ids(paths["predictions_jsonl"])
    pending = [
        q for q in questions
        if str(q.get("question_id", "")).strip() not in existing_ids
    ]

    if args.max_questions is not None:
        pending = pending[:args.max_questions]

    print(f"Already predicted: {len(existing_ids)}")
    print(f"Pending questions: {len(pending)}")

    retriever: Optional[LocalRetriever] = None

    if args.mode == "rag":
        retriever = LocalRetriever(
            index_path=Path(args.index_path),
            metadata_path=Path(args.metadata_path),
            all_nodes_path=Path(args.all_nodes_path),
            embedding_model_name=args.embedding_model_name,
            use_fp16=args.use_fp16,
            max_evidence_chars=args.max_evidence_chars,
            quiet_retrieval=not args.show_retrieval_progress,
            reranker_model_name=args.reranker_model_name,
            reranker_device=args.reranker_device,
            reranker_batch_size=args.reranker_batch_size,
            reranker_max_length=args.reranker_max_length,
            reranker_max_candidate_chars=args.reranker_max_candidate_chars,
            reranker_normalize=not args.no_reranker_normalize,
        )

    newly_success = 0
    newly_failed = 0

    try:
        for item in tqdm(pending, desc="Evaluating", unit="q"):
            qid = str(item.get("question_id", ""))

            try:
                retrieved_evidence: List[Dict[str, Any]] = []
                retrieval_info: Dict[str, Any] = {}

                if args.mode == "rag":
                    if retriever is None:
                        raise RuntimeError("Retriever is not initialized.")

                    query = build_retrieval_query(item)

                    retrieved_evidence, retrieval_info = retriever.search(
                        query=query,
                        top_k=args.top_k,
                        candidate_top_k=args.candidate_top_k,
                        threshold=args.threshold,
                        retrieval_mode=args.retrieval_mode,
                        failed_retrieval_policy=args.failed_retrieval_policy,
                        section_max_chars=args.section_max_chars,
                        section_max_siblings=args.section_max_siblings,
                        section_dedup_by_parent=not args.no_dedup_by_parent,
                        section_include_parent_heading=not args.no_parent_heading,
                    )

                    append_jsonl(
                        paths["retrieval_log_jsonl"],
                        {
                            "question_id": qid,
                            "gold_answer": item.get("gold_answer"),
                            "question": item.get("question"),
                            "mode": args.mode,
                            "run_name": run_name,
                            "retrieval_info": retrieval_info,
                            "retrieved_evidence": retrieved_evidence,
                            "retrieved_at": now_iso(),
                        },
                    )

                    system_prompt = RAG_SYSTEM_PROMPT
                    user_prompt = build_rag_prompt(item, retrieved_evidence)

                else:
                    system_prompt = NO_RAG_SYSTEM_PROMPT
                    user_prompt = build_no_rag_prompt(item)

                api_result = call_llm_with_retry(
                    client=client,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    max_retries=args.max_retries,
                    timeout_seconds=args.timeout_seconds,
                    question_id=qid,
                    save_prompts=args.save_prompts,
                )

                normalized = normalize_model_answer(
                    raw=api_result["raw_model_output"],
                    options=item["options"],
                )

                gold = clean_text(item.get("gold_answer", "")).upper()
                pred = normalized["predicted_answer"]
                is_correct = pred == gold

                output_record = {
                    **item,
                    "run_name": run_name,
                    "mode": args.mode,
                    "retrieval_mode": args.retrieval_mode if args.mode == "rag" else None,
                    "eval_model": model,
                    "temperature": args.temperature,
                    "top_k": args.top_k if args.mode == "rag" else None,
                    "candidate_top_k": args.candidate_top_k if args.mode == "rag" else None,
                    "threshold": args.threshold if args.mode == "rag" else None,
                    "predicted_answer": pred,
                    "is_correct": bool(is_correct),
                    "prediction_valid": normalized["prediction_valid"],
                    "prediction_confidence": normalized["prediction_confidence"],
                    "prediction_reason": normalized["prediction_reason"],
                    "retrieved_evidence": retrieved_evidence,
                    "retrieval_info": retrieval_info,
                    "top1_score": retrieval_info.get("top1_score"),
                    "retrieval_failed": retrieval_info.get("retrieval_failed"),
                    "n_evidence_used": retrieval_info.get("n_evidence_used"),
                    "_raw_model_output": api_result.get("raw_model_output"),
                    "_raw_response_text": api_result.get("raw_response_text"),
                    "_api_usage": api_result.get("api_usage"),
                    "_finish_reason": api_result.get("finish_reason"),
                    "_system_prompt": api_result.get("system_prompt"),
                    "_user_prompt": api_result.get("user_prompt"),
                    "evaluated_at": now_iso(),
                }

                append_jsonl(paths["predictions_jsonl"], output_record)
                newly_success += 1

            except KeyboardInterrupt:
                raise

            except Exception as e:
                append_jsonl(
                    paths["failures_jsonl"],
                    {
                        **item,
                        "run_name": run_name,
                        "mode": args.mode,
                        "eval_model": model,
                        "temperature": args.temperature,
                        "failed_at": now_iso(),
                        "error": repr(e),
                    },
                )

                newly_failed += 1
                print(f"\nFailed {qid}: {repr(e)}")

    except KeyboardInterrupt:
        print("\nInterrupted. Saved progress is kept.")

    print("\nEvaluation loop finished.")
    print(f"Newly succeeded: {newly_success}")
    print(f"Newly failed: {newly_failed}")

    df = save_predictions_csv(
        predictions_path=paths["predictions_jsonl"],
        csv_path=paths["predictions_csv"],
    )

    save_wrong_answers_csv(df, paths["wrong_answers_csv"])

    summary = compute_summary(df, config=config)

    paths["summary_json"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_summary_report(summary, paths["summary_report"])

    print("\nSaved outputs:")
    print(f"  Config:             {paths['config']}")
    print(f"  Predictions JSONL:  {paths['predictions_jsonl']}")
    print(f"  Predictions CSV:    {paths['predictions_csv']}")
    print(f"  Wrong answers CSV:  {paths['wrong_answers_csv']}")
    print(f"  Failures JSONL:     {paths['failures_jsonl']}")
    print(f"  Retrieval log:      {paths['retrieval_log_jsonl']}")
    print(f"  Summary JSON:       {paths['summary_json']}")
    print(f"  Summary report:     {paths['summary_report']}")
    print("\nDone.")


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MCQ evaluation with no-RAG or RAG-based pipelines."
    )

    parser.add_argument(
        "--input_path",
        type=str,
        default="data_examples/sample_mcq_questions.jsonl",
        help="Input MCQ JSONL file.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs_example/eval",
        help="Base output directory.",
    )

    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Run name. If omitted, a name is generated from the configuration.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["no_rag", "rag"],
        required=True,
        help="Evaluation mode.",
    )

    parser.add_argument(
        "--retrieval_mode",
        type=str,
        default="section",
        choices=["plain", "flat", "section", "rerank_section"],
        help=(
            "RAG retrieval mode. Use 'flat' for Flat RAG indexes, "
            "'plain' for structure-preserving node retrieval without section expansion, "
            "'section' for structure-preserving RAG with section expansion, "
            "and 'rerank_section' for section expansion with reranking."
        ),
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Final top-k evidence nodes or seed nodes.",
    )

    parser.add_argument(
        "--candidate_top_k",
        type=int,
        default=10,
        help="Candidate top-k retrieved from FAISS before filtering or reranking.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional similarity threshold. If omitted, no threshold filtering is applied.",
    )

    parser.add_argument(
        "--failed_retrieval_policy",
        type=str,
        default="top1_fallback",
        choices=["top1_fallback", "no_evidence"],
        help="Policy used when no retrieved node passes the threshold.",
    )

    parser.add_argument(
        "--index_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/faiss_index.bin",
        help="FAISS index path.",
    )

    parser.add_argument(
        "--metadata_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/node_metadata.csv",
        help="Node metadata path.",
    )

    parser.add_argument(
        "--all_nodes_path",
        type=str,
        default="outputs_example/nodes/knowledge_nodes.csv",
        help="All parsed nodes path.",
    )

    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model used for query encoding.",
    )

    parser.add_argument(
        "--max_evidence_chars",
        type=int,
        default=700,
        help="Maximum characters per fine-grained evidence node.",
    )

    parser.add_argument(
        "--section_max_chars",
        type=int,
        default=1600,
        help="Maximum characters per expanded section package.",
    )

    parser.add_argument(
        "--section_max_siblings",
        type=int,
        default=12,
        help="Maximum sibling nodes included in one expanded section package.",
    )

    parser.add_argument(
        "--no_dedup_by_parent",
        action="store_true",
        help="Disable deduplication of expanded section packages by parent_id.",
    )

    parser.add_argument(
        "--no_parent_heading",
        action="store_true",
        help="Do not include parent heading/title path in expanded section packages.",
    )

    parser.add_argument(
        "--reranker_model_name",
        type=str,
        default="BAAI/bge-reranker-v2-m3",
        help="Cross-encoder reranker model name.",
    )

    parser.add_argument(
        "--reranker_device",
        type=str,
        default="cpu",
        choices=["cpu", "mps", "cuda", "auto"],
        help="Device for reranker inference.",
    )

    parser.add_argument(
        "--reranker_batch_size",
        type=int,
        default=8,
        help="Reranker batch size.",
    )

    parser.add_argument(
        "--reranker_max_length",
        type=int,
        default=512,
        help="Maximum token length for reranker tokenizer.",
    )

    parser.add_argument(
        "--reranker_max_candidate_chars",
        type=int,
        default=1000,
        help="Maximum characters per candidate passage used by reranker.",
    )

    parser.add_argument(
        "--no_reranker_normalize",
        action="store_true",
        help="Disable sigmoid normalization of reranker logits.",
    )

    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use fp16 for embedding model inference.",
    )

    parser.add_argument(
        "--show_retrieval_progress",
        action="store_true",
        help="Show internal retrieval progress bars.",
    )

    parser.add_argument(
        "--max_questions",
        type=int,
        default=None,
        help="Only evaluate the first N pending questions.",
    )

    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Maximum API retries per question.",
    )

    parser.add_argument(
        "--timeout_seconds",
        type=int,
        default=90,
        help="API timeout in seconds.",
    )

    parser.add_argument(
        "--save_prompts",
        action="store_true",
        help="Save full system and user prompts in predictions.jsonl.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove existing output files for this run before evaluation.",
    )

    args = parser.parse_args()

    if args.mode == "no_rag":
        args.retrieval_mode = "none"

    evaluate(args)


if __name__ == "__main__":
    main()