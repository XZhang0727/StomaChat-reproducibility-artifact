# -*- coding: utf-8 -*-
"""
03_retrieve_context.py

Retrieve relevant knowledge nodes from a BGE-M3 + FAISS index.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import faiss
import numpy as np
import pandas as pd


# ============================================================
# Utilities
# ============================================================

def clean_query(text: Any) -> str:
    text = str(text).strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)

    return text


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


def safe_int(x: Any, default: int = -1) -> int:
    try:
        if pd.isna(x):
            return default
        return int(x)
    except Exception:
        return default


def safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


# ============================================================
# Retriever
# ============================================================

class KnowledgeRetriever:
    def __init__(
        self,
        index_path: str = "outputs_example/indexes/bge_m3_faiss/faiss_index.bin",
        metadata_path: str = "outputs_example/indexes/bge_m3_faiss/node_metadata.csv",
        all_nodes_path: str = "outputs_example/nodes/knowledge_nodes.csv",
        model_name: str = "BAAI/bge-m3",
        use_fp16: bool = False,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.all_nodes_path = Path(all_nodes_path)
        self.model_name = model_name
        self.use_fp16 = use_fp16

        self.index = self._load_index()
        self.metadata = self._load_metadata()
        self.all_nodes = self._load_all_nodes()
        self.model = self._load_model()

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

        required_cols = [
            "faiss_id",
            "node_id",
            "source_id",
            "source_name",
            "title_path",
            "content",
        ]

        missing = [c for c in required_cols if c not in df.columns]

        if missing:
            raise ValueError(f"Metadata missing columns: {missing}")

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

    def _load_model(self) -> Any:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as e:
            raise ImportError(
                "FlagEmbedding is not installed. Please install it with:\n"
                "pip install FlagEmbedding"
            ) from e

        print(f"Loading query embedding model: {self.model_name}")

        return BGEM3FlagModel(
            self.model_name,
            use_fp16=self.use_fp16,
        )

    def encode_query(self, query: str) -> np.ndarray:
        query = clean_query(query)

        output = self.model.encode(
            [query],
            batch_size=1,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        q = np.asarray(output["dense_vecs"], dtype=np.float32)
        q = l2_normalize(q).astype(np.float32)

        return q

    def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: Optional[float] = None,
        candidate_top_k: Optional[int] = None,
        expand_mode: str = "none",
        max_expanded_nodes: int = 20,
    ) -> List[Dict[str, Any]]:
        if candidate_top_k is None:
            candidate_top_k = top_k

        candidate_top_k = max(candidate_top_k, top_k)

        q = self.encode_query(query)
        scores, ids = self.index.search(q, candidate_top_k)

        retrieved: List[Dict[str, Any]] = []

        for rank, (score, faiss_id) in enumerate(zip(scores[0], ids[0]), start=1):
            faiss_id = int(faiss_id)

            if faiss_id < 0:
                continue

            if faiss_id not in self.metadata.index:
                continue

            row = self.metadata.loc[faiss_id]
            score = float(score)

            above_threshold = True
            if threshold is not None:
                above_threshold = score >= threshold

            record = {
                "rank": rank,
                "faiss_id": faiss_id,
                "score": score,
                "above_threshold": above_threshold,
                "node_id": safe_str(row.get("node_id")),
                "source_id": safe_str(row.get("source_id")),
                "source_name": safe_str(row.get("source_name")),
                "node_level": safe_int(row.get("node_level")),
                "node_kind": safe_str(row.get("node_kind")),
                "title": safe_str(row.get("title")),
                "title_path": safe_str(row.get("title_path")),
                "parent_id": safe_str(row.get("parent_id")),
                "content": safe_str(row.get("content")),
                "content_length": safe_int(row.get("content_length"), default=0),
                "content_type": safe_str(row.get("content_type")),
                "retrieval_type": "faiss",
            }

            retrieved.append(record)

        if threshold is not None:
            filtered = [r for r in retrieved if r["above_threshold"]]

            if filtered:
                retrieved = filtered
            elif retrieved:
                retrieved = retrieved[:1]
                retrieved[0]["below_threshold_fallback"] = True

        retrieved = retrieved[:top_k]

        if expand_mode != "none":
            return self.expand_context(
                retrieved,
                expand_mode=expand_mode,
                max_expanded_nodes=max_expanded_nodes,
            )

        return retrieved

    def expand_context(
        self,
        retrieved: List[Dict[str, Any]],
        expand_mode: str = "parent",
        max_expanded_nodes: int = 20,
    ) -> List[Dict[str, Any]]:
        if expand_mode not in {"parent", "siblings", "children", "all"}:
            raise ValueError(
                "expand_mode must be one of: none, parent, siblings, children, all"
            )

        results: List[Dict[str, Any]] = []
        seen_node_ids: Set[str] = set()

        def add_record(record: Dict[str, Any]) -> None:
            node_id = safe_str(record.get("node_id"))

            if not node_id or node_id in seen_node_ids:
                return

            seen_node_ids.add(node_id)
            results.append(record)

        def node_row_to_record(
            row: pd.Series,
            retrieval_type: str,
            base_rank: int,
        ) -> Dict[str, Any]:
            return {
                "rank": base_rank,
                "faiss_id": None,
                "score": None,
                "above_threshold": None,
                "node_id": safe_str(row.get("node_id")),
                "source_id": safe_str(row.get("source_id")),
                "source_name": safe_str(row.get("source_name")),
                "node_level": safe_int(row.get("node_level")),
                "node_kind": safe_str(row.get("node_kind")),
                "title": safe_str(row.get("title")),
                "title_path": safe_str(row.get("title_path")),
                "parent_id": safe_str(row.get("parent_id")),
                "content": safe_str(row.get("content")),
                "content_length": safe_int(row.get("content_length"), default=0),
                "content_type": safe_str(row.get("content_type")),
                "retrieval_type": retrieval_type,
            }

        for r in retrieved:
            add_record(r)

            node_id = safe_str(r.get("node_id"))
            parent_id = safe_str(r.get("parent_id"))
            base_rank = safe_int(r.get("rank"), default=0)

            if expand_mode in {"parent", "all"} and parent_id:
                parent_rows = self.all_nodes[
                    self.all_nodes["node_id"].astype(str) == parent_id
                ]

                for _, row in parent_rows.iterrows():
                    add_record(
                        node_row_to_record(
                            row,
                            retrieval_type="parent_context",
                            base_rank=base_rank,
                        )
                    )

            if expand_mode in {"siblings", "all"} and parent_id:
                sibling_rows = self.all_nodes[
                    (self.all_nodes["parent_id"].astype(str) == parent_id)
                    & (self.all_nodes["node_id"].astype(str) != node_id)
                    & (self.all_nodes["is_indexable_bool"])
                ]

                sibling_rows = sibling_rows.head(5)

                for _, row in sibling_rows.iterrows():
                    add_record(
                        node_row_to_record(
                            row,
                            retrieval_type="sibling_context",
                            base_rank=base_rank,
                        )
                    )

            if expand_mode in {"children", "all"} and node_id:
                child_rows = self.all_nodes[
                    (self.all_nodes["parent_id"].astype(str) == node_id)
                    & (self.all_nodes["is_indexable_bool"])
                ]

                child_rows = child_rows.head(5)

                for _, row in child_rows.iterrows():
                    add_record(
                        node_row_to_record(
                            row,
                            retrieval_type="child_context",
                            base_rank=base_rank,
                        )
                    )

            if len(results) >= max_expanded_nodes:
                break

        return results[:max_expanded_nodes]


# ============================================================
# Output helpers
# ============================================================

def print_results(
    query: str,
    results: List[Dict[str, Any]],
    max_content_chars: int = 600,
) -> None:
    print("\n" + "=" * 100)
    print("Query:")
    print(query)
    print("=" * 100)

    for i, r in enumerate(results, start=1):
        score = r.get("score")
        score_text = "NA" if score is None else f"{float(score):.4f}"

        print("\n" + "-" * 100)
        print(f"Evidence {i}")
        print(f"retrieval_type: {r.get('retrieval_type')}")
        print(
            f"rank: {r.get('rank')} | "
            f"score: {score_text} | "
            f"above_threshold: {r.get('above_threshold')}"
        )
        print(f"node_id: {r.get('node_id')}")
        print(f"source: {r.get('source_name')}")
        print(f"title_path: {r.get('title_path')}")
        print("content:")

        content = safe_str(r.get("content"))
        print(content[:max_content_chars])


def save_results_jsonl(
    query: str,
    results: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as f:
        for r in results:
            record = {
                "query": query,
                **r,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve context from a BGE-M3 + FAISS index."
    )

    parser.add_argument(
        "--query",
        type=str,
        default="What should be considered when skin around a stoma becomes red and irritated?",
        help="Query text.",
    )

    parser.add_argument(
        "--index_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/faiss_index.bin",
        help="Path to FAISS index.",
    )

    parser.add_argument(
        "--metadata_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/node_metadata.csv",
        help="Path to node metadata.",
    )

    parser.add_argument(
        "--all_nodes_path",
        type=str,
        default="outputs_example/nodes/knowledge_nodes.csv",
        help="Path to all parsed nodes.",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model name.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Final top-k retrieved nodes.",
    )

    parser.add_argument(
        "--candidate_top_k",
        type=int,
        default=10,
        help="Candidate top-k retrieved from FAISS before optional filtering.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional similarity threshold.",
    )

    parser.add_argument(
        "--expand_mode",
        type=str,
        default="none",
        choices=["none", "parent", "siblings", "children", "all"],
        help="Context expansion mode.",
    )

    parser.add_argument(
        "--max_expanded_nodes",
        type=int,
        default=20,
        help="Maximum number of context nodes after expansion.",
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="Save retrieval results as JSONL.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="outputs_example/logs/retrieval_test.jsonl",
        help="Output JSONL path when --save is used.",
    )

    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use fp16 model inference.",
    )

    args = parser.parse_args()

    retriever = KnowledgeRetriever(
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        all_nodes_path=args.all_nodes_path,
        model_name=args.model_name,
        use_fp16=args.use_fp16,
    )

    results = retriever.search(
        query=args.query,
        top_k=args.top_k,
        candidate_top_k=args.candidate_top_k,
        threshold=args.threshold,
        expand_mode=args.expand_mode,
        max_expanded_nodes=args.max_expanded_nodes,
    )

    print_results(args.query, results)

    if args.save:
        save_results_jsonl(
            query=args.query,
            results=results,
            output_path=Path(args.output_path),
        )

        print(f"\nSaved retrieval results to: {args.output_path}")


if __name__ == "__main__":
    main()