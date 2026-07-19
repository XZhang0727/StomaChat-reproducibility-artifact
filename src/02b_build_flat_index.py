# -*- coding: utf-8 -*-
"""
02b_build_flat_index.py

Build Flat RAG baseline indexes from Markdown files.

Flat RAG means:
- use the same Markdown source files;
- do NOT parse Markdown hierarchy;
- do NOT preserve title_path or parent-child relations;
- split each full Markdown file into ordinary fixed-length chunks;
- embed chunks with BGE-M3;
- build a FAISS index for each chunk size.

Default outputs:
    outputs_example/flat_rag/chunk_200/
    outputs_example/flat_rag/chunk_300/
    outputs_example/flat_rag/chunk_500/

This script is intended for reproducible ablation experiments comparing
conventional flat chunk-based RAG with the final structure-preserving RAG system.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

# Suppress HuggingFace / tokenizer progress bars as early as possible.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# Defaults
# ============================================================

DEFAULT_INPUT_DIR = "data_examples/knowledge_base"
DEFAULT_OUTPUT_BASE_DIR = "outputs_example/flat_rag"

DEFAULT_CHUNK_SIZES = [200, 300, 500]
DEFAULT_CHUNK_OVERLAP = 50

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_LENGTH = 8192


# ============================================================
# Utility functions
# ============================================================

def clean_text(x: Any) -> str:
    text = "" if x is None else str(x)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)

    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)

    with path.open("w", encoding="utf-8") as f:
        for row in df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)

    return vectors / norms


def safe_source_id(index: int, path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", path.stem).strip("_")

    if not stem:
        stem = f"source_{index:03d}"

    return f"SRC_{index:03d}_{stem}"


def count_cjk_chars(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


# ============================================================
# Flat chunking
# ============================================================

def split_text_flat(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_chars: int = 20,
) -> List[str]:
    """
    Simple flat chunking baseline.

    This function does not use Markdown heading hierarchy. It treats the
    entire file as ordinary text. The chunk size and overlap are character-based,
    which is suitable for Chinese-language text.
    """
    text = clean_text(text)

    if not text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # Remove Markdown heading symbols but keep heading words as ordinary text.
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)

    # Split by paragraph first.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    # Break overly long paragraphs by punctuation or hard window.
    units: List[str] = []

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
            continue

        sentences = re.split(r"(?<=[。！？；.!?;])", paragraph)
        buffer = ""

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            if len(buffer) + len(sentence) <= chunk_size:
                buffer += sentence
            else:
                if buffer:
                    units.append(buffer)

                if len(sentence) <= chunk_size:
                    buffer = sentence
                else:
                    for i in range(0, len(sentence), chunk_size):
                        part = sentence[i:i + chunk_size].strip()

                        if part:
                            units.append(part)

                    buffer = ""

        if buffer:
            units.append(buffer)

    chunks: List[str] = []
    current = ""

    for unit in units:
        if not current:
            current = unit
            continue

        if len(current) + 2 + len(unit) <= chunk_size:
            current = current + "\n\n" + unit
        else:
            chunks.append(current.strip())

            if chunk_overlap > 0 and len(current) > chunk_overlap:
                overlap_text = current[-chunk_overlap:]
                current = overlap_text + "\n\n" + unit
            else:
                current = unit

    if current.strip():
        chunks.append(current.strip())

    chunks = [
        clean_text(chunk)
        for chunk in chunks
        if len(clean_text(chunk)) >= min_chunk_chars
    ]

    return chunks


# ============================================================
# Input reading and flat node construction
# ============================================================

def read_markdown_files(input_dir: Path) -> List[Dict[str, str]]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(
        [
            path
            for path in input_dir.rglob("*.md")
            if path.is_file() and not path.name.startswith(".")
        ]
    )

    if not files:
        raise FileNotFoundError(f"No Markdown files found in {input_dir}")

    rows: List[Dict[str, str]] = []

    for i, path in enumerate(files, start=1):
        text = path.read_text(encoding="utf-8", errors="ignore")
        source_id = safe_source_id(i, path)

        rows.append(
            {
                "source_id": source_id,
                "source_name": path.stem,
                "source_file": path.name,
                "text": clean_text(text),
            }
        )

    return rows


def build_flat_nodes(
    markdown_rows: List[Dict[str, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    node_no = 0

    for source in markdown_rows:
        chunks = split_text_flat(
            source["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, chunk in enumerate(chunks, start=1):
            node_id = f"FLAT_{chunk_size}_{node_no:06d}"

            records.append(
                {
                    "node_id": node_id,
                    "source_id": source["source_id"],
                    "source_name": source["source_name"],
                    "source_file": source["source_file"],
                    "node_level": 0,
                    "node_kind": "flat_chunk",
                    "title": "",
                    "title_path": "",
                    "parent_id": "",
                    "content": chunk,
                    "content_length": len(chunk),
                    "content_char_length": len(chunk),
                    "content_cjk_length": count_cjk_chars(chunk),
                    "child_count": 0,
                    "has_children": False,
                    "chunk_index": chunk_index,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "retrieval_text": chunk,
                    "content_type": "flat_chunk",
                    "is_indexable": True,
                }
            )

            node_no += 1

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError("No flat chunks were created.")

    return df


# ============================================================
# Embedding and FAISS index
# ============================================================

def load_bge_m3(model_name: str, use_fp16: bool):
    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError as e:
        raise ImportError(
            "FlagEmbedding is not installed. Please install it with: pip install FlagEmbedding"
        ) from e

    print(f"Loading embedding model: {model_name}")

    # Suppress HuggingFace / FlagEmbedding internal progress bars.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model = BGEM3FlagModel(model_name, use_fp16=use_fp16)

    print("Embedding model loaded.")

    return model


def embed_texts(
    model,
    texts: List[str],
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    vectors: List[np.ndarray] = []

    n_batches = math.ceil(len(texts) / batch_size)

    for start in tqdm(
        range(0, len(texts), batch_size),
        total=n_batches,
        desc="Embedding flat chunks",
        unit="batch",
        ncols=100,
    ):
        batch = texts[start:start + batch_size]

        # Suppress internal progress bars printed by FlagEmbedding for each encode call.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            output = model.encode(
                batch,
                batch_size=batch_size,
                max_length=max_length,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )

        dense = np.asarray(output["dense_vecs"], dtype=np.float32)
        vectors.append(dense)

    arr = np.vstack(vectors).astype(np.float32)
    arr = l2_normalize(arr).astype(np.float32)

    return arr


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    dim = vectors.shape[1]
    base_index = faiss.IndexFlatIP(dim)
    index = faiss.IndexIDMap2(base_index)

    ids = np.arange(len(vectors), dtype=np.int64)
    index.add_with_ids(vectors, ids)

    return index


# ============================================================
# Save outputs
# ============================================================

def save_flat_index_outputs(
    out_dir: Path,
    nodes: pd.DataFrame,
    vectors: np.ndarray,
    index: faiss.Index,
    manifest: Dict[str, Any],
) -> None:
    ensure_dir(out_dir)

    flat_nodes_csv = out_dir / "flat_nodes.csv"
    flat_nodes_jsonl = out_dir / "flat_nodes.jsonl"
    metadata_csv = out_dir / "node_metadata.csv"
    embeddings_path = out_dir / "embeddings.npy"
    index_path = out_dir / "faiss_index.bin"
    manifest_path = out_dir / "flat_index_manifest.json"
    embedding_texts_path = out_dir / "embedding_texts.jsonl"

    nodes.to_csv(flat_nodes_csv, index=False, encoding="utf-8-sig")
    save_jsonl(nodes, flat_nodes_jsonl)

    metadata = nodes.copy()
    metadata.insert(0, "faiss_id", np.arange(len(metadata), dtype=int))
    metadata.to_csv(metadata_csv, index=False, encoding="utf-8-sig")

    np.save(embeddings_path, vectors)

    faiss.write_index(index, str(index_path))

    with embedding_texts_path.open("w", encoding="utf-8") as f:
        for i, row in nodes.iterrows():
            item = {
                "faiss_id": int(i),
                "node_id": row["node_id"],
                "text": row["retrieval_text"],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    manifest["outputs"] = {
        "flat_nodes_csv": str(flat_nodes_csv),
        "flat_nodes_jsonl": str(flat_nodes_jsonl),
        "node_metadata_csv": str(metadata_csv),
        "embeddings_npy": str(embeddings_path),
        "faiss_index": str(index_path),
        "embedding_texts_jsonl": str(embedding_texts_path),
        "manifest": str(manifest_path),
    }

    write_json(manifest_path, manifest)

    print("\nSaved outputs:")
    print(f"  Flat nodes CSV:      {flat_nodes_csv}")
    print(f"  Flat nodes JSONL:    {flat_nodes_jsonl}")
    print(f"  Metadata CSV:        {metadata_csv}")
    print(f"  Embeddings NPY:      {embeddings_path}")
    print(f"  FAISS index:         {index_path}")
    print(f"  Embedding texts:     {embedding_texts_path}")
    print(f"  Manifest:            {manifest_path}")


# ============================================================
# Build one chunk-size index
# ============================================================

def build_one_flat_index(
    input_dir: Path,
    output_base_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model_name: str,
    batch_size: int,
    max_length: int,
    use_fp16: bool,
    force: bool,
) -> Dict[str, Any]:
    start_time = time.time()

    out_dir = output_base_dir / f"chunk_{chunk_size}"

    if out_dir.exists() and not force:
        existing_manifest = out_dir / "flat_index_manifest.json"

        if existing_manifest.exists():
            print("\n" + "=" * 100)
            print(f"Flat index already exists for chunk_size={chunk_size}. Use --force to rebuild.")
            print(f"Manifest: {existing_manifest}")
            print("=" * 100)

            try:
                return json.loads(existing_manifest.read_text(encoding="utf-8"))
            except Exception:
                return {
                    "status": "existing_manifest_unreadable",
                    "chunk_size": chunk_size,
                    "output_dir": str(out_dir),
                }

    ensure_dir(out_dir)

    print("\n" + "=" * 100)
    print("Build Flat RAG baseline index")
    print("=" * 100)
    print(f"Input dir:              {input_dir}")
    print(f"Chunk size:             {chunk_size}")
    print(f"Chunk overlap:          {chunk_overlap}")
    print(f"Output dir:             {out_dir}")
    print(f"Embedding model:        {embedding_model_name}")
    print(f"Embedding batch size:   {batch_size}")
    print(f"Embedding max length:   {max_length}")
    print(f"Use fp16:               {use_fp16}")

    markdown_rows = read_markdown_files(input_dir)

    print(f"\nMarkdown files: {len(markdown_rows)}")

    nodes = build_flat_nodes(
        markdown_rows=markdown_rows,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    print("\nFlat chunk statistics:")
    print(f"n_chunks:              {len(nodes)}")
    print(f"mean_content_length:   {nodes['content_length'].mean():.2f}")
    print(f"median_content_length: {nodes['content_length'].median():.2f}")
    print(f"min_content_length:    {nodes['content_length'].min()}")
    print(f"max_content_length:    {nodes['content_length'].max()}")

    model = load_bge_m3(
        model_name=embedding_model_name,
        use_fp16=use_fp16,
    )

    vectors = embed_texts(
        model=model,
        texts=nodes["retrieval_text"].astype(str).tolist(),
        batch_size=batch_size,
        max_length=max_length,
    )

    index = build_faiss_index(vectors)

    elapsed_seconds = round(time.time() - start_time, 2)

    manifest: Dict[str, Any] = {
        "rag_type": "flat_chunk_baseline",
        "description": (
            "Flat RAG baseline index built from ordinary fixed-length chunks "
            "without Markdown hierarchy parsing or section expansion."
        ),
        "input_dir": str(input_dir),
        "output_dir": str(out_dir),
        "n_markdown_files": len(markdown_rows),
        "source_files": [
            {
                "source_id": row["source_id"],
                "source_name": row["source_name"],
                "source_file": row["source_file"],
            }
            for row in markdown_rows
        ],
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunking_unit": "characters",
        "min_chunk_chars": 20,
        "markdown_hierarchy_preserved": False,
        "title_path_preserved": False,
        "parent_child_relations_preserved": False,
        "section_expansion_enabled": False,
        "embedding_model_name": embedding_model_name,
        "embedding_type": "dense",
        "max_length": max_length,
        "batch_size": batch_size,
        "use_fp16": use_fp16,
        "vector_normalization": "L2",
        "faiss_index_type": "IndexFlatIP wrapped by IndexIDMap2",
        "similarity_metric": (
            "inner product over L2-normalized vectors, equivalent to cosine similarity"
        ),
        "n_indexed_nodes": int(len(nodes)),
        "embedding_dimension": int(vectors.shape[1]),
        "index_ntotal": int(index.ntotal),
        "chunk_length_stats": {
            "mean": float(nodes["content_length"].mean()),
            "median": float(nodes["content_length"].median()),
            "min": int(nodes["content_length"].min()),
            "max": int(nodes["content_length"].max()),
        },
        "elapsed_seconds": elapsed_seconds,
    }

    save_flat_index_outputs(
        out_dir=out_dir,
        nodes=nodes,
        vectors=vectors,
        index=index,
        manifest=manifest,
    )

    print("\nDone.")
    print(f"Elapsed seconds: {elapsed_seconds}")

    return manifest


# ============================================================
# Main
# ============================================================

def parse_chunk_sizes(values: Sequence[str]) -> List[int]:
    chunk_sizes: List[int] = []

    for value in values:
        for part in str(value).split(","):
            part = part.strip()

            if not part:
                continue

            chunk_sizes.append(int(part))

    if not chunk_sizes:
        raise ValueError("At least one chunk size must be provided.")

    unique_sizes = list(dict.fromkeys(chunk_sizes))

    return unique_sizes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Flat RAG baseline FAISS indexes from Markdown files."
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing Markdown files.",
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help=(
            "Single flat chunk size in characters. "
            "If provided, overrides --chunk_sizes."
        ),
    )

    parser.add_argument(
        "--chunk_sizes",
        nargs="*",
        default=[str(x) for x in DEFAULT_CHUNK_SIZES],
        help=(
            "One or more flat chunk sizes in characters. "
            "Examples: --chunk_sizes 200 300 500 or --chunk_sizes 200,300,500."
        ),
    )

    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Chunk overlap in characters.",
    )

    parser.add_argument(
        "--output_base_dir",
        type=str,
        default=DEFAULT_OUTPUT_BASE_DIR,
        help="Base output directory.",
    )

    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model name.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Embedding batch size.",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Embedding max length.",
    )

    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use fp16 for BGE-M3.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild indexes even if manifest files already exist.",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_base_dir = Path(args.output_base_dir)

    if args.chunk_size is not None:
        chunk_sizes = [int(args.chunk_size)]
    else:
        chunk_sizes = parse_chunk_sizes(args.chunk_sizes)

    print("=" * 100)
    print("Flat RAG baseline index construction")
    print("=" * 100)
    print(f"Input dir:        {input_dir}")
    print(f"Output base dir:  {output_base_dir}")
    print(f"Chunk sizes:      {chunk_sizes}")
    print(f"Chunk overlap:    {args.chunk_overlap}")

    all_manifests: List[Dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        manifest = build_one_flat_index(
            input_dir=input_dir,
            output_base_dir=output_base_dir,
            chunk_size=chunk_size,
            chunk_overlap=args.chunk_overlap,
            embedding_model_name=args.embedding_model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
            use_fp16=args.use_fp16,
            force=args.force,
        )

        all_manifests.append(manifest)

    combined_manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "src/02b_build_flat_index.py",
        "rag_type": "flat_chunk_baseline",
        "input_dir": str(input_dir),
        "output_base_dir": str(output_base_dir),
        "chunk_sizes": chunk_sizes,
        "chunk_overlap": args.chunk_overlap,
        "embedding_model_name": args.embedding_model_name,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "use_fp16": args.use_fp16,
        "n_indexes": len(all_manifests),
        "indexes": [
            {
                "chunk_size": manifest.get("chunk_size"),
                "output_dir": manifest.get("output_dir"),
                "n_indexed_nodes": manifest.get("n_indexed_nodes"),
                "embedding_dimension": manifest.get("embedding_dimension"),
                "index_ntotal": manifest.get("index_ntotal"),
            }
            for manifest in all_manifests
        ],
    }

    ensure_dir(output_base_dir)

    combined_manifest_path = output_base_dir / "flat_rag_manifest.json"

    write_json(combined_manifest_path, combined_manifest)

    print("\n" + "=" * 100)
    print("All requested Flat RAG indexes completed")
    print("=" * 100)
    print(f"Combined manifest: {combined_manifest_path}")

    for manifest in all_manifests:
        print(
            f"  chunk_{manifest.get('chunk_size')}: "
            f"{manifest.get('n_indexed_nodes', 'NA')} chunks"
        )

    print("=" * 100)


if __name__ == "__main__":
    main()