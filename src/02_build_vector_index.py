# -*- coding: utf-8 -*-
"""
02_build_vector_index.py

Build a dense-vector FAISS index from parsed knowledge nodes.

This public script is designed for synthetic or user-provided data.
The original study knowledge sources are not redistributed in this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# Utilities
# ============================================================

def parse_bool_series(series: pd.Series) -> pd.Series:
    """Convert boolean-like values from CSV into true booleans."""
    if series.dtype == bool:
        return series

    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes", "y", "t"]
    )


def clean_text_for_embedding(text: Any) -> str:
    """Mild text cleaning before embedding."""
    if not isinstance(text, str):
        text = ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("　", " ")
    text = re.sub(r"\n\n[：:]\s*", "\n\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    return "\n".join(lines).strip()


def sha256_text(text: str) -> str:
    """Return SHA-256 hash of text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    L2-normalize embeddings.

    After normalization, inner product is equivalent to cosine similarity.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)

    return vectors / norms


def load_nodes(nodes_path: Path) -> pd.DataFrame:
    """Load parsed nodes and keep only indexable rows."""
    if not nodes_path.exists():
        raise FileNotFoundError(f"Node file not found: {nodes_path}")

    df = pd.read_csv(nodes_path)

    required_cols = [
        "node_id",
        "source_id",
        "source_name",
        "source_file",
        "node_level",
        "node_kind",
        "title",
        "title_path",
        "parent_id",
        "content",
        "content_length",
        "retrieval_text",
        "is_indexable",
    ]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns in node table: {missing}")

    df["is_indexable_bool"] = parse_bool_series(df["is_indexable"])

    indexable_df = df[df["is_indexable_bool"]].copy()
    indexable_df["retrieval_text_clean"] = (
        indexable_df["retrieval_text"]
        .fillna("")
        .map(clean_text_for_embedding)
    )

    indexable_df = indexable_df[
        indexable_df["retrieval_text_clean"].str.len() > 0
    ].copy()

    indexable_df = indexable_df.reset_index(drop=True)
    indexable_df["faiss_id"] = np.arange(len(indexable_df), dtype=np.int64)

    return indexable_df


# ============================================================
# Embedding model
# ============================================================

def load_bge_m3_model(model_name: str, use_fp16: bool = False) -> Any:
    """Load BGE-M3 using FlagEmbedding."""
    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError as e:
        raise ImportError(
            "FlagEmbedding is not installed. Please install it with:\n"
            "pip install FlagEmbedding"
        ) from e

    print(f"Loading embedding model: {model_name}")
    print(f"use_fp16: {use_fp16}")

    return BGEM3FlagModel(
        model_name,
        use_fp16=use_fp16,
    )


def encode_texts_bge_m3(
    model: Any,
    texts: List[str],
    batch_size: int = 8,
    max_length: int = 8192,
) -> np.ndarray:
    """Encode texts into dense embeddings using BGE-M3."""
    all_embeddings: List[np.ndarray] = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch_texts = texts[start:start + batch_size]

        output = model.encode(
            batch_texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        dense_vecs = np.asarray(output["dense_vecs"], dtype=np.float32)
        all_embeddings.append(dense_vecs)

    return np.vstack(all_embeddings).astype(np.float32)


# ============================================================
# FAISS index
# ============================================================

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build an exact inner-product FAISS index.

    Because embeddings are L2-normalized, IndexFlatIP scores are cosine similarities.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")

    n_vectors, dim = embeddings.shape

    print(f"Building FAISS index: n_vectors={n_vectors}, dim={dim}")

    base_index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap2(base_index)

    ids = np.arange(n_vectors, dtype=np.int64)
    index.add_with_ids(embeddings, ids)

    if index.ntotal != n_vectors:
        raise RuntimeError(
            f"FAISS index size mismatch: index.ntotal={index.ntotal}, expected={n_vectors}"
        )

    return index


def test_search(index: faiss.Index, embeddings: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
    """Run a simple self-search check."""
    if len(embeddings) == 0:
        return {
            "top_k": top_k,
            "self_retrieval_passed": False,
            "message": "No embeddings available.",
        }

    query = embeddings[0:1]
    scores, ids = index.search(query, top_k)

    return {
        "query_id": 0,
        "top_k": top_k,
        "retrieved_ids": ids[0].astype(int).tolist(),
        "scores": scores[0].astype(float).tolist(),
        "self_retrieval_passed": int(ids[0][0]) == 0,
    }


# ============================================================
# Save outputs
# ============================================================

def save_embedding_texts_jsonl(df: pd.DataFrame, output_path: Path) -> None:
    """Save local embedding text records for reproducibility and debugging."""
    with output_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = {
                "faiss_id": int(row["faiss_id"]),
                "node_id": str(row["node_id"]),
                "source_id": str(row["source_id"]),
                "source_name": str(row["source_name"]),
                "title_path": str(row["title_path"]),
                "retrieval_text_clean": str(row["retrieval_text_clean"]),
                "text_sha256": sha256_text(str(row["retrieval_text_clean"])),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_outputs(
    index: faiss.Index,
    embeddings: np.ndarray,
    metadata_df: pd.DataFrame,
    output_dir: Path,
    stats: Dict[str, Any],
) -> None:
    """Save FAISS index, embeddings, metadata, and index statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = output_dir / "faiss_index.bin"
    embeddings_path = output_dir / "embeddings.npy"
    metadata_path = output_dir / "node_metadata.csv"
    stats_path = output_dir / "index_stats.json"
    texts_path = output_dir / "embedding_texts.jsonl"

    faiss.write_index(index, str(index_path))
    np.save(embeddings_path, embeddings)

    keep_cols = [
        "faiss_id",
        "node_id",
        "source_id",
        "source_name",
        "source_file",
        "node_level",
        "node_kind",
        "title",
        "title_path",
        "parent_id",
        "content",
        "content_length",
        "content_char_length",
        "content_cjk_length",
        "child_count",
        "has_children",
        "content_type",
        "retrieval_text_clean",
    ]

    existing_cols = [c for c in keep_cols if c in metadata_df.columns]
    metadata_df[existing_cols].to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig",
    )

    save_embedding_texts_jsonl(metadata_df, texts_path)

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\nSaved outputs:")
    print(f"  FAISS index: {index_path}")
    print(f"  Embeddings: {embeddings_path}")
    print(f"  Metadata: {metadata_path}")
    print(f"  Stats: {stats_path}")
    print(f"  Embedding texts: {texts_path}")


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build BGE-M3 dense embeddings and a FAISS vector index."
    )

    parser.add_argument(
        "--nodes_path",
        type=str,
        default="outputs_example/nodes/knowledge_nodes.csv",
        help="Path to parsed knowledge_nodes.csv.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss",
        help="Output directory for the FAISS index and metadata.",
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model name.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for embedding.",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=8192,
        help="Maximum token length for BGE-M3.",
    )

    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use fp16 inference. Default fp32 is safer on CPU.",
    )

    args = parser.parse_args()

    start_time = time.time()

    nodes_path = Path(args.nodes_path)
    output_dir = Path(args.output_dir)

    print("Nodes path:", nodes_path)
    print("Output dir:", output_dir)

    df = load_nodes(nodes_path)

    print(f"\nLoaded indexable nodes: {len(df)}")

    if len(df) == 0:
        raise ValueError("No indexable nodes found. Please check the is_indexable column.")

    lengths = df["retrieval_text_clean"].str.len()

    print("\nText length summary:")
    print(lengths.describe().to_string())

    texts = df["retrieval_text_clean"].tolist()

    model = load_bge_m3_model(
        model_name=args.model_name,
        use_fp16=args.use_fp16,
    )

    embeddings = encode_texts_bge_m3(
        model=model,
        texts=texts,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    print(f"\nRaw embedding shape: {embeddings.shape}")
    print(f"Raw embedding dtype: {embeddings.dtype}")

    embeddings = l2_normalize(embeddings).astype(np.float32)

    norm_check = np.linalg.norm(
        embeddings[: min(10, len(embeddings))],
        axis=1,
    )

    print("\nL2 norm check for first vectors:")
    print(norm_check)

    index = build_faiss_index(embeddings)

    search_check = test_search(index, embeddings, top_k=5)

    print("\nSelf-search sanity check:")
    print(json.dumps(search_check, ensure_ascii=False, indent=2))

    elapsed_seconds = round(time.time() - start_time, 2)

    stats = {
        "embedding_model": args.model_name,
        "embedding_type": "dense",
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "use_fp16": bool(args.use_fp16),
        "vector_normalization": "L2",
        "faiss_index_type": "IndexFlatIP wrapped by IndexIDMap2",
        "similarity_metric": "inner product over L2-normalized vectors; equivalent to cosine similarity",
        "n_indexed_nodes": int(len(df)),
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_dtype": str(embeddings.dtype),
        "index_ntotal": int(index.ntotal),
        "self_search_check": search_check,
        "elapsed_seconds": elapsed_seconds,
    }

    save_outputs(
        index=index,
        embeddings=embeddings,
        metadata_df=df,
        output_dir=output_dir,
        stats=stats,
    )

    print("\nIndex building completed.")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()