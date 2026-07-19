# -*- coding: utf-8 -*-
"""
01_preprocess_knowledge_base.py

Parse structured Markdown files into hierarchical knowledge nodes for
structure-preserving retrieval-augmented generation.

This public script is designed for reproducibility with synthetic or
user-provided Markdown files. The original study knowledge sources are not
redistributed in this repository.

Example input:
    data_examples/knowledge_base/*.md

Example output:
    outputs_example/nodes/knowledge_nodes.csv
    outputs_example/nodes/knowledge_nodes.jsonl
    outputs_example/nodes/knowledge_parse_stats.csv
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ============================================================
# Regex patterns
# ============================================================

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Bold bullet headings, for example:
# * **Topic title** additional text
BOLD_BULLET_RE = re.compile(
    r"^(?P<indent>\s*)[-*+]\s+\*\*(?P<title>.+?)\*\*\s*(?P<rest>.*)$"
)

# Plain title bullets, for example:
# * Topic: explanatory text
PLAIN_TITLE_BULLET_RE = re.compile(
    r"^(?P<indent>\s*)[-*+]\s+(?P<title>[^：:]{1,40})[：:]\s*(?P<rest>.+?)\s*$"
)

# General bullet lines.
GENERAL_BULLET_RE = re.compile(r"^(?P<indent>\s*)[-*+]\s+(?P<text>.+?)\s*$")

# Standalone bold pseudo-headings.
STANDALONE_BOLD_LINE_RE = re.compile(r"^\s*\*\*(?P<title>.+?)\*\*\s*$")

# Standalone numbered pseudo-headings.
STANDALONE_NUMBERED_TITLE_RE = re.compile(
    r"^\s*(?P<title>(?:[（(]?\s*(?:[一二三四五六七八九十百千万]+|\d+)\s*[）)]?\s*[\.．、]?\s*)"
    r"[^。；;：:]{1,50})\s*$"
)

PURE_NUMBER_RE = re.compile(
    r"^\s*[（(]?\s*(?:[一二三四五六七八九十百千万]+|\d+)\s*[）)]?\s*[\.．、]?\s*$"
)

STARTS_WITH_NUMBER_RE = re.compile(
    r"^\s*[（(]?\s*(?:[一二三四五六七八九十百千万]+|\d+)\s*[）)]?\s*[\.．、]?\s*"
)


# ============================================================
# Node model
# ============================================================

@dataclass
class Node:
    node_id: str
    source_id: str
    source_name: str
    source_file: str

    node_level: int
    node_kind: str
    title: str
    title_path: str
    parent_id: Optional[str]

    content: str
    content_length: int
    content_char_length: int
    content_cjk_length: int

    child_count: int
    has_children: bool

    retrieval_text: str
    content_type: str
    is_indexable: bool


# ============================================================
# Basic utilities
# ============================================================

def read_text_safely(path: Path) -> str:
    """Read Markdown text with common encodings."""
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    last_error: Optional[Exception] = None

    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Failed to read {path}. Last error: {last_error}",
    )


def clean_markdown_inline(text: Any) -> str:
    """Remove simple inline Markdown markers while preserving semantic text."""
    if text is None:
        return ""

    text = str(text).strip()
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    text = text.replace("　", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_title(title: Any) -> str:
    """Normalize a node title."""
    title = clean_markdown_inline(title)
    title = title.strip(" #\t")
    title = title.rstrip("：:")
    title = re.sub(r"\s+", " ", title)

    return title.strip()


def normalize_content_lines(lines: List[str]) -> str:
    """
    Normalize content lines.

    Bullet markers are preserved because they may encode procedural,
    classificatory, or stepwise information.
    """
    cleaned: List[str] = []
    blank_count = 0

    for line in lines:
        line = line.rstrip()

        if not line.strip():
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
            continue

        blank_count = 0
        cleaned.append(line)

    content = "\n".join(cleaned).strip()
    content = re.sub(r"\n{3,}", "\n\n", content)

    return content


def cjk_length(text: str) -> int:
    """Roughly count CJK characters."""
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def simple_content_length(text: str) -> int:
    """Use character length as a language-agnostic lightweight length measure."""
    return len(text.strip())


def infer_source_id(file_path: Path, index: int) -> str:
    """Use leading numeric prefix if available; otherwise use file order."""
    m = re.match(r"^(\d+)[_\-]", file_path.stem)
    if m:
        return f"S{int(m.group(1)):02d}"

    return f"S{index:02d}"


def infer_source_name(file_path: Path) -> str:
    """Remove leading numeric prefix from filename."""
    name = file_path.stem
    name = re.sub(r"^\d+[_\-]", "", name)

    return name


def indent_to_depth(indent: str) -> int:
    """
    Convert Markdown indentation to a soft bullet depth.

    Two spaces are treated as one soft level so the parser is tolerant
    to common Markdown indentation styles.
    """
    indent = indent.replace("\t", "    ")

    return len(indent) // 2


def looks_like_short_heading(text: str, max_len: int = 60) -> bool:
    """
    Decide whether a line can be treated as a pseudo-heading.

    This avoids converting long narrative sentences into headings.
    """
    text = clean_markdown_inline(text)

    if not text:
        return False

    if len(text) > max_len:
        return False

    if text.endswith(("。", "；", ";")):
        return False

    return True


def make_short_title_from_rest(number_title: str, rest: str, max_len: int = 42) -> str:
    """
    If the bold part of a bullet is only a number, use the beginning of the
    following text as the title.
    """
    rest_clean = clean_markdown_inline(rest)
    rest_clean = re.split(r"[。；;，,\n]", rest_clean)[0].strip()

    if len(rest_clean) > max_len:
        rest_clean = rest_clean[:max_len] + "..."

    return f"{number_title.strip()} {rest_clean}".strip()


# ============================================================
# Lightweight content label
# ============================================================

def classify_content_type(title_path: str, content: str) -> str:
    """
    Return a lightweight generic label.

    The public artifact does not include a study-specific clinical taxonomy.
    Downstream retrieval relies on title_path and content rather than this label.
    """
    return "general"


# ============================================================
# Markdown parser
# ============================================================

class MarkdownTreeParser:
    """
    Structure-preserving Markdown parser.

    Core rules:
        1. Markdown heading levels define the main structural tree.
        2. Meaningful bold, title-like, or numbered bullets can become child nodes.
        3. Sibling bullets with the same indentation remain siblings.
        4. Nested bullet level depends on indentation, not on the previous node.
    """

    CONTAINER_FOR_BULLETS = {
        "source",
        "heading",
        "standalone_bold_line",
        "standalone_numbered_title",
    }

    CONTAINER_FOR_STANDALONE_NUMBERED = {
        "source",
        "heading",
        "standalone_bold_line",
    }

    def __init__(self, source_id: str, source_name: str, source_file: str):
        self.source_id = source_id
        self.source_name = source_name
        self.source_file = source_file

        self.raw_nodes: List[Dict[str, Any]] = []
        self.stack: List[Dict[str, Any]] = []
        self.counter = 0

        self._start_node(
            title=source_name,
            node_level=0,
            node_kind="source",
            parent_id=None,
        )

    def _new_node_id(self) -> str:
        self.counter += 1
        return f"{self.source_id}_N{self.counter:05d}"

    def _current_parent_for_level(self, node_level: int) -> Optional[Dict[str, Any]]:
        """
        Pop stack until the top node has a lower level than the new node.

        This keeps same-level headings and bullets as siblings.
        """
        while self.stack and self.stack[-1]["node_level"] >= node_level:
            self.stack.pop()

        return self.stack[-1] if self.stack else None

    def _build_title_path(self, title: str, parent: Optional[Dict[str, Any]]) -> str:
        if parent is None:
            return title

        parent_path = parent["title_path"]

        return f"{parent_path} > {title}" if parent_path else title

    def _start_node(
        self,
        title: str,
        node_level: int,
        node_kind: str,
        parent_id: Optional[str] = None,
        initial_content: str = "",
    ) -> Dict[str, Any]:
        title = normalize_title(title)

        parent = None

        if parent_id is None:
            parent = self._current_parent_for_level(node_level)
            parent_id = parent["node_id"] if parent else None
        else:
            parent = next(
                (n for n in self.raw_nodes if n["node_id"] == parent_id),
                None,
            )

        node = {
            "node_id": self._new_node_id(),
            "source_id": self.source_id,
            "source_name": self.source_name,
            "source_file": self.source_file,
            "node_level": node_level,
            "node_kind": node_kind,
            "title": title,
            "title_path": self._build_title_path(title, parent),
            "parent_id": parent_id,
            "content_lines": [],
        }

        if initial_content.strip():
            node["content_lines"].append(initial_content.strip())

        self.raw_nodes.append(node)
        self.stack.append(node)

        return node

    def _append_to_current(self, line: str) -> None:
        if not self.stack:
            self._start_node(
                title=self.source_name,
                node_level=0,
                node_kind="source",
                parent_id=None,
            )

        self.stack[-1]["content_lines"].append(line.rstrip())

    def _nearest_container_level(self, allowed_kinds: set[str]) -> int:
        """
        Find nearest valid container level in stack.
        """
        for node in reversed(self.stack):
            if node["node_kind"] in allowed_kinds:
                return int(node["node_level"])

        return 0

    def _handle_heading(self, line: str) -> bool:
        m = HEADING_RE.match(line)
        if not m:
            return False

        level = len(m.group(1))
        title = normalize_title(m.group(2))

        self._start_node(
            title=title,
            node_level=level,
            node_kind="heading",
        )

        return True

    def _handle_standalone_bold_line(self, line: str) -> bool:
        m = STANDALONE_BOLD_LINE_RE.match(line)
        if not m:
            return False

        title = normalize_title(m.group("title"))

        if not looks_like_short_heading(title, max_len=60):
            self._append_to_current(line)
            return True

        base_level = self._nearest_container_level({"source", "heading"})
        node_level = base_level + 1

        self._start_node(
            title=title,
            node_level=node_level,
            node_kind="standalone_bold_line",
        )

        return True

    def _handle_standalone_numbered_title(self, line: str) -> bool:
        m = STANDALONE_NUMBERED_TITLE_RE.match(line)
        if not m:
            return False

        title = normalize_title(m.group("title"))

        if not looks_like_short_heading(title, max_len=60):
            self._append_to_current(line)
            return True

        if title.endswith(("。", "；", ";")):
            self._append_to_current(line)
            return True

        base_level = self._nearest_container_level(self.CONTAINER_FOR_STANDALONE_NUMBERED)
        node_level = base_level + 1

        self._start_node(
            title=title,
            node_level=node_level,
            node_kind="standalone_numbered_title",
        )

        return True

    def _handle_bold_bullet(self, line: str) -> bool:
        m = BOLD_BULLET_RE.match(line)
        if not m:
            return False

        indent = m.group("indent")
        raw_title = normalize_title(m.group("title"))
        rest = m.group("rest").strip()

        base_level = self._nearest_container_level(self.CONTAINER_FOR_BULLETS)
        bullet_depth = indent_to_depth(indent)
        node_level = base_level + 1 + bullet_depth

        if PURE_NUMBER_RE.match(raw_title) and rest:
            title = make_short_title_from_rest(raw_title, rest)
            initial_content = rest
        else:
            title = raw_title
            initial_content = rest

        if len(title) > 80:
            self._append_to_current(line)
            return True

        self._start_node(
            title=title,
            node_level=node_level,
            node_kind="bold_bullet",
            initial_content=initial_content,
        )

        return True

    def _handle_plain_title_bullet(self, line: str) -> bool:
        m = PLAIN_TITLE_BULLET_RE.match(line)
        if not m:
            return False

        indent = m.group("indent")
        title = normalize_title(m.group("title"))
        rest = m.group("rest").strip()

        if len(title) > 30:
            self._append_to_current(line)
            return True

        base_level = self._nearest_container_level(self.CONTAINER_FOR_BULLETS)
        bullet_depth = indent_to_depth(indent)
        node_level = base_level + 1 + bullet_depth

        self._start_node(
            title=title,
            node_level=node_level,
            node_kind="plain_title_bullet",
            initial_content=rest,
        )

        return True

    def _handle_general_bullet(self, line: str) -> bool:
        """
        General bullet lines are usually kept as content.

        If a bullet starts with a numbered expression followed by a colon,
        it can be treated as a meaningful child node.
        """
        m = GENERAL_BULLET_RE.match(line)
        if not m:
            return False

        text = m.group("text").strip()
        indent = m.group("indent")

        if STARTS_WITH_NUMBER_RE.match(text):
            colon_match = re.match(r"(?P<title>[^：:]{1,50})[：:]\s*(?P<rest>.+)", text)

            if colon_match:
                title = normalize_title(colon_match.group("title"))
                rest = colon_match.group("rest").strip()

                base_level = self._nearest_container_level(self.CONTAINER_FOR_BULLETS)
                bullet_depth = indent_to_depth(indent)
                node_level = base_level + 1 + bullet_depth

                self._start_node(
                    title=title,
                    node_level=node_level,
                    node_kind="numbered_bullet",
                    initial_content=rest,
                )

                return True

        self._append_to_current(line)

        return True

    def parse(self, markdown_text: str) -> List[Node]:
        lines = markdown_text.splitlines()

        for raw_line in lines:
            line = raw_line.rstrip()

            if not line.strip():
                self._append_to_current("")
                continue

            if self._handle_heading(line):
                continue

            if self._handle_standalone_bold_line(line):
                continue

            if self._handle_standalone_numbered_title(line):
                continue

            if self._handle_bold_bullet(line):
                continue

            if self._handle_plain_title_bullet(line):
                continue

            if self._handle_general_bullet(line):
                continue

            self._append_to_current(line)

        return self._finalize_nodes()

    def _finalize_nodes(self) -> List[Node]:
        child_counts: Dict[str, int] = {}

        for raw in self.raw_nodes:
            parent_id = raw.get("parent_id")
            if parent_id:
                child_counts[parent_id] = child_counts.get(parent_id, 0) + 1

        finalized: List[Node] = []

        for raw in self.raw_nodes:
            content = normalize_content_lines(raw["content_lines"])
            content_len = simple_content_length(content)
            char_len = len(content)
            cjk_len = cjk_length(content)

            title_path = raw["title_path"]
            retrieval_text = f"{title_path}\n\n{content}".strip()
            content_type = classify_content_type(title_path, content)

            child_count = child_counts.get(raw["node_id"], 0)
            has_children = child_count > 0

            is_indexable = (
                content_len >= 10
                and raw["node_kind"] != "source"
            )

            finalized.append(
                Node(
                    node_id=raw["node_id"],
                    source_id=raw["source_id"],
                    source_name=raw["source_name"],
                    source_file=raw["source_file"],
                    node_level=raw["node_level"],
                    node_kind=raw["node_kind"],
                    title=raw["title"],
                    title_path=title_path,
                    parent_id=raw["parent_id"],
                    content=content,
                    content_length=content_len,
                    content_char_length=char_len,
                    content_cjk_length=cjk_len,
                    child_count=child_count,
                    has_children=has_children,
                    retrieval_text=retrieval_text,
                    content_type=content_type,
                    is_indexable=is_indexable,
                )
            )

        return finalized


# ============================================================
# Pipeline
# ============================================================

def parse_all_markdown(input_dir: Path) -> List[Node]:
    md_files = sorted(input_dir.glob("*.md"))

    if not md_files:
        raise FileNotFoundError(f"No .md files found in: {input_dir}")

    all_nodes: List[Node] = []

    for i, md_file in enumerate(md_files, start=1):
        source_id = infer_source_id(md_file, i)
        source_name = infer_source_name(md_file)

        print(f"Parsing {source_id}: {md_file.name}")

        text = read_text_safely(md_file)
        parser = MarkdownTreeParser(
            source_id=source_id,
            source_name=source_name,
            source_file=md_file.name,
        )

        nodes = parser.parse(text)
        all_nodes.extend(nodes)

        indexable_count = sum(n.is_indexable for n in nodes)
        print(f"  nodes: {len(nodes)} | indexable: {indexable_count}")

    return all_nodes


def build_stats(nodes: List[Node]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    by_source: Dict[str, List[Node]] = {}

    for node in nodes:
        by_source.setdefault(node.source_id, []).append(node)

    for source_id, source_nodes in by_source.items():
        indexable_nodes = [n for n in source_nodes if n.is_indexable]
        lengths = [n.content_length for n in indexable_nodes]

        rows.append(
            {
                "source_id": source_id,
                "source_name": source_nodes[0].source_name,
                "total_nodes": len(source_nodes),
                "indexable_nodes": len(indexable_nodes),
                "mean_content_length": round(statistics.mean(lengths), 2) if lengths else 0,
                "median_content_length": round(statistics.median(lengths), 2) if lengths else 0,
                "min_content_length": min(lengths) if lengths else 0,
                "max_content_length": max(lengths) if lengths else 0,
            }
        )

    all_indexable = [n for n in nodes if n.is_indexable]
    all_lengths = [n.content_length for n in all_indexable]

    rows.append(
        {
            "source_id": "ALL",
            "source_name": "All sources",
            "total_nodes": len(nodes),
            "indexable_nodes": len(all_indexable),
            "mean_content_length": round(statistics.mean(all_lengths), 2) if all_lengths else 0,
            "median_content_length": round(statistics.median(all_lengths), 2) if all_lengths else 0,
            "min_content_length": min(all_lengths) if all_lengths else 0,
            "max_content_length": max(all_lengths) if all_lengths else 0,
        }
    )

    return pd.DataFrame(rows)


def save_outputs(nodes: List[Node], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    records = [asdict(n) for n in nodes]
    df = pd.DataFrame(records)

    csv_path = output_dir / "knowledge_nodes.csv"
    jsonl_path = output_dir / "knowledge_nodes.jsonl"
    stats_path = output_dir / "knowledge_parse_stats.csv"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats_df = build_stats(nodes)
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    print("\nSaved outputs:")
    print(f"  {csv_path}")
    print(f"  {jsonl_path}")
    print(f"  {stats_path}")

    print("\nSummary:")
    print(stats_df.to_string(index=False))

    if not df.empty:
        kind_counts = df["node_kind"].value_counts().reset_index()
        kind_counts.columns = ["node_kind", "count"]

        print("\nNode kind counts:")
        print(kind_counts.to_string(index=False))

        level_counts = df["node_level"].value_counts().sort_index().reset_index()
        level_counts.columns = ["node_level", "count"]

        print("\nNode level counts:")
        print(level_counts.to_string(index=False))


def quality_check(output_dir: Path) -> None:
    """
    Print simple quality checks after parsing.
    """
    csv_path = output_dir / "knowledge_nodes.csv"

    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)

    if df.empty:
        return

    df["path_depth"] = df["title_path"].astype(str).str.count(">") + 1

    print("\nQuality check:")
    print(f"  Total rows: {len(df)}")
    print(f"  Indexable rows: {int(df['is_indexable'].sum())}")
    print(f"  Max node_level: {df['node_level'].max()}")
    print(f"  Max path_depth: {df['path_depth'].max()}")

    print("\nDeepest title paths:")
    cols = ["node_id", "node_level", "node_kind", "title", "title_path", "content_length"]
    print(
        df.sort_values("path_depth", ascending=False)[cols]
        .head(10)
        .to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse structured Markdown files into hierarchical RAG nodes."
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default="data_examples/knowledge_base",
        help="Directory containing Markdown files.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs_example/nodes",
        help="Directory for parsed node outputs.",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print("Input dir:", input_dir)
    print("Output dir:", output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    nodes = parse_all_markdown(input_dir)
    save_outputs(nodes, output_dir)
    quality_check(output_dir)


if __name__ == "__main__":
    main()