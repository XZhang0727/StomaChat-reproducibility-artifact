# -*- coding: utf-8 -*-
"""
06_summarize_results.py

Summarize ablation and sensitivity analysis results.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ============================================================
# Default paths and selected configuration
# ============================================================

DEFAULT_EVAL_DIR = "outputs_example/eval"
DEFAULT_OUTPUT_DIR = "outputs_example/summary_results"

FINAL_SELECTED_CONFIG = {
    "pipeline": "Structure-preserving RAG with section expansion",
    "top_k": 10,
    "candidate_top_k": 10,
    "threshold": "None",
    "temperature": 0.0,
    "reranker": "No",
}


# ============================================================
# Expected run names
# ============================================================

MAIN_ABLATION_RUNS = [
    {
        "stage": "Baseline",
        "configuration": "No-RAG baseline: DeepSeek-V4-Pro",
        "run_name": "ablation_no_rag",
        "pipeline_type": "No retrieval",
        "key_parameter": "base_model=deepseek-v4-pro, temperature=0.0",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Flat RAG, chunk size = 200",
        "run_name": "ablation_flat_rag_chunk_200",
        "pipeline_type": "Flat chunk-based FAISS retrieval",
        "key_parameter": "chunk_size=200, top_k=3, threshold=None, temperature=0.0",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Flat RAG, chunk size = 300",
        "run_name": "ablation_flat_rag_chunk_300",
        "pipeline_type": "Flat chunk-based FAISS retrieval",
        "key_parameter": "chunk_size=300, top_k=3, threshold=None, temperature=0.0",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Flat RAG, chunk size = 500",
        "run_name": "ablation_flat_rag_chunk_500",
        "pipeline_type": "Flat chunk-based FAISS retrieval",
        "key_parameter": "chunk_size=500, top_k=3, threshold=None, temperature=0.0",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Structure-preserving RAG",
        "run_name": "ablation_structure_preserving_rag",
        "pipeline_type": "Structure-preserving node retrieval",
        "key_parameter": "top_k=3, threshold=None, temperature=0.0, section_expansion=No",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Structure-preserving RAG + section expansion",
        "run_name": "ablation_structure_preserving_rag_section_expansion",
        "pipeline_type": "Structure-preserving node retrieval + section expansion",
        "key_parameter": "top_k=3, threshold=None, temperature=0.0, section_expansion=Yes",
    },
    {
        "stage": "Retrieval ablation",
        "configuration": "Structure-preserving RAG + section expansion + rerank",
        "run_name": "ablation_structure_preserving_rag_section_expansion_rerank",
        "pipeline_type": "Structure-preserving retrieval + reranking + section expansion",
        "key_parameter": "candidate_top_k=20, top_k=3, threshold=None, temperature=0.0",
    },
]

TOPK_RUNS = [
    {"top_k": 1, "run_name": "sens_topk_1"},
    {"top_k": 3, "run_name": "sens_topk_3"},
    {"top_k": 5, "run_name": "sens_topk_5"},
    {"top_k": 10, "run_name": "sens_topk_10"},
]

THRESHOLD_RUNS = [
    {"threshold": "None", "run_name": "sens_threshold_none"},
    {"threshold": "0.5", "run_name": "sens_threshold_0p5"},
    {"threshold": "0.6", "run_name": "sens_threshold_0p6"},
    {"threshold": "0.7", "run_name": "sens_threshold_0p7"},
]

TEMPERATURE_RUNS = [
    {"temperature": "0.0", "rep": 1, "run_name": "sens_temperature_0p0_rep1"},
    {"temperature": "0.0", "rep": 2, "run_name": "sens_temperature_0p0_rep2"},
    {"temperature": "0.0", "rep": 3, "run_name": "sens_temperature_0p0_rep3"},
    {"temperature": "0.3", "rep": 1, "run_name": "sens_temperature_0p3_rep1"},
    {"temperature": "0.3", "rep": 2, "run_name": "sens_temperature_0p3_rep2"},
    {"temperature": "0.3", "rep": 3, "run_name": "sens_temperature_0p3_rep3"},
    {"temperature": "0.9", "rep": 1, "run_name": "sens_temperature_0p9_rep1"},
    {"temperature": "0.9", "rep": 2, "run_name": "sens_temperature_0p9_rep2"},
    {"temperature": "0.9", "rep": 3, "run_name": "sens_temperature_0p9_rep3"},
]


# ============================================================
# Basic IO
# ============================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except Exception:
                continue

    return rows


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def percent(x: Any, digits: int = 2) -> str:
    try:
        return f"{float(x) * 100:.{digits}f}"
    except Exception:
        return ""


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")

    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5) / denom

    return center - margin, center + margin


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._\n"

    df2 = df.copy()

    for col in df2.columns:
        df2[col] = df2[col].apply(lambda x: "" if pd.isna(x) else str(x))

    cols = list(df2.columns)

    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")

    for _, row in df2.iterrows():
        values = [
            str(row[c]).replace("\n", " ").replace("|", "\\|")
            for c in cols
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, output_dir: Path, stem: str) -> None:
    ensure_dir(output_dir)

    df.to_csv(
        output_dir / f"{stem}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (output_dir / f"{stem}.md").write_text(
        df_to_markdown(df),
        encoding="utf-8",
    )

def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series

    return series.astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes", "y", "t"]
    )

# ============================================================
# Load run outputs
# ============================================================

def load_predictions(run_dir: Path) -> pd.DataFrame:
    pred_path = run_dir / "predictions.csv"

    if not pred_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(pred_path)
    except Exception:
        return pd.DataFrame()


def extract_accuracy_from_predictions(df: pd.DataFrame) -> Tuple[Any, Any, Any]:
    if df.empty:
        return "", "", ""

    n = len(df)

    if "is_correct" in df.columns:
        try:
            correct = int(parse_bool_series(df["is_correct"]).sum())
            return n, correct, correct / n
        except Exception:
            pass

    if "correct" in df.columns:
        try:
            correct = int(parse_bool_series(df["correct"]).sum())
            return n, correct, correct / n
        except Exception:
            pass

    return n, "", ""


def extract_retrieval_stats(run_dir: Path) -> Dict[str, Any]:
    log_path = run_dir / "retrieval_log.jsonl"

    empty = {
        "retrieval_failed_count": "",
        "retrieval_failed_rate": "",
        "mean_top1_score": "",
        "median_top1_score": "",
        "mean_n_evidence_used": "",
        "mean_section_expanded_node_count": "",
        "mean_section_context_chars": "",
    }

    if not log_path.exists():
        return empty

    rows = read_jsonl(log_path)

    if not rows:
        return empty

    top1_scores: List[float] = []
    evidence_used: List[float] = []
    section_counts: List[float] = []
    section_chars: List[float] = []
    failed_count = 0
    valid_count = 0

    for row in rows:
        info = row.get("retrieval_info", row)

        if not isinstance(info, dict):
            continue

        valid_count += 1

        if info.get("retrieval_failed", False):
            failed_count += 1

        if info.get("top1_score") is not None:
            try:
                top1_scores.append(float(info["top1_score"]))
            except Exception:
                pass

        if info.get("n_evidence_used") is not None:
            try:
                evidence_used.append(float(info["n_evidence_used"]))
            except Exception:
                pass

        counts = info.get("section_expanded_node_counts")
        if isinstance(counts, list) and counts:
            vals = []
            for x in counts:
                try:
                    vals.append(float(x))
                except Exception:
                    pass
            if vals:
                section_counts.append(sum(vals) / len(vals))

        chars = info.get("section_context_char_lengths")
        if isinstance(chars, list) and chars:
            vals = []
            for x in chars:
                try:
                    vals.append(float(x))
                except Exception:
                    pass
            if vals:
                section_chars.append(sum(vals) / len(vals))

    def mean(vals: List[float]) -> Any:
        if not vals:
            return ""
        return round(sum(vals) / len(vals), 6)

    def median(vals: List[float]) -> Any:
        if not vals:
            return ""
        return round(float(pd.Series(vals).median()), 6)

    failed_rate = ""
    if valid_count > 0:
        failed_rate = round(failed_count / valid_count, 6)

    return {
        "retrieval_failed_count": failed_count,
        "retrieval_failed_rate": failed_rate,
        "mean_top1_score": mean(top1_scores),
        "median_top1_score": median(top1_scores),
        "mean_n_evidence_used": mean(evidence_used),
        "mean_section_expanded_node_count": mean(section_counts),
        "mean_section_context_chars": round(sum(section_chars) / len(section_chars), 1)
        if section_chars else "",
    }


def load_run_result(eval_dir: Path, run_name: str) -> Dict[str, Any]:
    run_dir = eval_dir / run_name

    summary = read_json(run_dir / "summary.json")
    config = read_json(run_dir / "config.json")
    pred_df = load_predictions(run_dir)

    n = summary.get("n")
    correct = summary.get("correct")
    accuracy = summary.get("accuracy")

    if n is None or correct is None or accuracy is None:
        n2, correct2, accuracy2 = extract_accuracy_from_predictions(pred_df)
        n = n if n is not None else n2
        correct = correct if correct is not None else correct2
        accuracy = accuracy if accuracy is not None else accuracy2

    retrieval = extract_retrieval_stats(run_dir)

    if n in [None, ""]:
        return {
            "run_name": run_name,
            "status": "missing",
            "n": "",
            "correct": "",
            "accuracy": "",
            "accuracy_%": "",
            "95%CI_%": "",
            "top_k": config.get("top_k", ""),
            "candidate_top_k": config.get("candidate_top_k", ""),
            "temperature": config.get("temperature", ""),
            "threshold": config.get("threshold", ""),
            "retrieval_mode": config.get("retrieval_mode", ""),
            **retrieval,
        }

    try:
        n_int = int(n)
        correct_int = int(correct)
        ci_low, ci_high = wilson_ci(correct_int, n_int)
        ci_text = f"{percent(ci_low)}–{percent(ci_high)}"
    except Exception:
        ci_text = ""

    return {
        "run_name": run_name,
        "status": "complete",
        "n": n,
        "correct": correct,
        "accuracy": round(float(accuracy), 6) if accuracy not in [None, ""] else "",
        "accuracy_%": percent(accuracy) if accuracy not in [None, ""] else "",
        "95%CI_%": ci_text,
        "top_k": config.get("top_k", ""),
        "candidate_top_k": config.get("candidate_top_k", ""),
        "temperature": config.get("temperature", ""),
        "threshold": "None" if config.get("threshold", "") is None else config.get("threshold", ""),
        "retrieval_mode": config.get("retrieval_mode", ""),
        **retrieval,
    }


# ============================================================
# Main tables
# ============================================================

def build_main_ablation_table(eval_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for item in MAIN_ABLATION_RUNS:
        result = load_run_result(eval_dir, item["run_name"])

        rows.append(
            {
                "stage": item["stage"],
                "configuration": item["configuration"],
                "pipeline_type": item["pipeline_type"],
                "key_parameter": item["key_parameter"],
                "run_name": item["run_name"],
                "status": result["status"],
                "n": result["n"],
                "correct": result["correct"],
                "accuracy": result["accuracy"],
                "accuracy_%": result["accuracy_%"],
                "95%CI_%": result["95%CI_%"],
                "retrieval_failed_count": result.get("retrieval_failed_count", ""),
                "retrieval_failed_rate": result.get("retrieval_failed_rate", ""),
                "mean_top1_score": result.get("mean_top1_score", ""),
                "mean_n_evidence_used": result.get("mean_n_evidence_used", ""),
            }
        )

    return pd.DataFrame(rows)


def build_topk_table(eval_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for item in TOPK_RUNS:
        result = load_run_result(eval_dir, item["run_name"])

        rows.append(
            {
                "analysis": "top_k sensitivity",
                "pipeline": "Structure-preserving RAG with section expansion",
                "top_k": item["top_k"],
                "threshold": "None",
                "temperature": 0.0,
                "run_name": item["run_name"],
                "status": result["status"],
                "n": result["n"],
                "correct": result["correct"],
                "accuracy": result["accuracy"],
                "accuracy_%": result["accuracy_%"],
                "95%CI_%": result["95%CI_%"],
                "retrieval_failed_count": result.get("retrieval_failed_count", ""),
                "retrieval_failed_rate": result.get("retrieval_failed_rate", ""),
                "mean_n_evidence_used": result.get("mean_n_evidence_used", ""),
                "mean_section_expanded_node_count": result.get("mean_section_expanded_node_count", ""),
                "mean_section_context_chars": result.get("mean_section_context_chars", ""),
            }
        )

    return pd.DataFrame(rows)


def build_threshold_table(eval_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for item in THRESHOLD_RUNS:
        result = load_run_result(eval_dir, item["run_name"])

        rows.append(
            {
                "analysis": "threshold sensitivity",
                "pipeline": "Structure-preserving RAG with section expansion",
                "top_k": 10,
                "threshold": item["threshold"],
                "temperature": 0.0,
                "run_name": item["run_name"],
                "status": result["status"],
                "n": result["n"],
                "correct": result["correct"],
                "accuracy": result["accuracy"],
                "accuracy_%": result["accuracy_%"],
                "95%CI_%": result["95%CI_%"],
                "retrieval_failed_count": result.get("retrieval_failed_count", ""),
                "retrieval_failed_rate": result.get("retrieval_failed_rate", ""),
                "mean_top1_score": result.get("mean_top1_score", ""),
                "mean_n_evidence_used": result.get("mean_n_evidence_used", ""),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Temperature stability
# ============================================================

def _find_answer_column(df: pd.DataFrame) -> Optional[str]:
    candidate_cols = [
        "predicted_answer",
        "predicted_option",
        "predicted_choice",
        "prediction",
        "pred",
        "model_prediction",
        "parsed_answer",
        "selected_option",
        "model_answer",
    ]

    for col in candidate_cols:
        if col in df.columns:
            return col

    return None


def _normalize_choice(x: Any) -> str:
    if pd.isna(x):
        return ""

    s = str(x).strip().upper()

    if not s:
        return ""

    for ch in ["A", "B", "C", "D", "E"]:
        if s == ch or s.startswith(ch):
            return ch

    return ""


def build_temperature_run_table(eval_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for item in TEMPERATURE_RUNS:
        result = load_run_result(eval_dir, item["run_name"])
        run_dir = eval_dir / item["run_name"]
        pred_df = load_predictions(run_dir)

        invalid_count = ""

        if not pred_df.empty:
            answer_col = _find_answer_column(pred_df)

            if answer_col is not None:
                invalid_count = int(
                    (pred_df[answer_col].apply(_normalize_choice) == "").sum()
                )

        rows.append(
            {
                "analysis": "temperature stability",
                "pipeline": "Structure-preserving RAG with section expansion",
                "top_k": 10,
                "threshold": "None",
                "temperature": item["temperature"],
                "rep": item["rep"],
                "run_name": item["run_name"],
                "status": result["status"],
                "n": result["n"],
                "correct": result["correct"],
                "accuracy": result["accuracy"],
                "accuracy_%": result["accuracy_%"],
                "95%CI_%": result["95%CI_%"],
                "invalid_count": invalid_count,
                "retrieval_failed_count": result.get("retrieval_failed_count", ""),
            }
        )

    return pd.DataFrame(rows)


def build_temperature_answer_matrix(eval_dir: Path) -> pd.DataFrame:
    merged: Optional[pd.DataFrame] = None

    for item in TEMPERATURE_RUNS:
        run_name = item["run_name"]
        run_dir = eval_dir / run_name
        pred_df = load_predictions(run_dir)

        col_name = f"temp{item['temperature']}_rep{item['rep']}"

        if pred_df.empty:
            continue

        pred_df = pred_df.copy()

        qid_col = None
        for candidate in ["question_id", "qid", "id", "item_id", "index"]:
            if candidate in pred_df.columns:
                qid_col = candidate
                break

        if qid_col is None:
            pred_df["question_key"] = list(range(len(pred_df)))
        else:
            pred_df["question_key"] = pred_df[qid_col].astype(str)

        answer_col = _find_answer_column(pred_df)

        if answer_col is None:
            pred_df[col_name] = ""
        else:
            pred_df[col_name] = pred_df[answer_col].apply(_normalize_choice)

        small = pred_df[["question_key", col_name]].copy()

        if merged is None:
            merged = small
        else:
            merged = pd.merge(
                merged,
                small,
                on="question_key",
                how="outer",
            )

    if merged is None:
        return pd.DataFrame()

    return merged.sort_values("question_key").reset_index(drop=True)


def build_within_temperature_pairwise_table(answer_df: pd.DataFrame) -> pd.DataFrame:
    if answer_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []

    for temp in ["0.0", "0.3", "0.9"]:
        cols = [
            f"temp{temp}_rep1",
            f"temp{temp}_rep2",
            f"temp{temp}_rep3",
        ]

        existing_cols = [c for c in cols if c in answer_df.columns]
        pairs = []

        if len(existing_cols) >= 2:
            pairs.extend(list(zip(existing_cols, existing_cols[1:])))

        if len(existing_cols) == 3:
            pairs.append((existing_cols[0], existing_cols[2]))

        for col_a, col_b in pairs:
            sub = answer_df[[col_a, col_b]].copy()
            valid = (
                (sub[col_a].astype(str) != "")
                & (sub[col_b].astype(str) != "")
            )
            sub = sub[valid]

            if sub.empty:
                n_compared = 0
                agree_count = ""
                agreement = ""
            else:
                agree_count = int(
                    (sub[col_a].astype(str) == sub[col_b].astype(str)).sum()
                )
                n_compared = len(sub)
                agreement = agree_count / n_compared

            rows.append(
                {
                    "temperature": temp,
                    "comparison": f"{col_a} vs {col_b}",
                    "n_compared": n_compared,
                    "agree_count": agree_count,
                    "pairwise_agreement": round(agreement, 6) if agreement != "" else "",
                    "pairwise_agreement_%": percent(agreement) if agreement != "" else "",
                }
            )

    return pd.DataFrame(rows)


def build_temperature_group_summary(
    temperature_run_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for temp in ["0.0", "0.3", "0.9"]:
        sub = temperature_run_df[
            (temperature_run_df["temperature"].astype(str) == temp)
            & (temperature_run_df["status"] == "complete")
        ].copy()

        acc = pd.to_numeric(sub["accuracy"], errors="coerce").dropna()

        if len(acc) > 0:
            mean_acc = float(acc.mean())
            sd_acc = float(acc.std(ddof=1)) if len(acc) >= 2 else 0.0
            min_acc = float(acc.min())
            max_acc = float(acc.max())
        else:
            mean_acc = sd_acc = min_acc = max_acc = ""

        pair_sub = pairwise_df[pairwise_df["temperature"].astype(str) == temp].copy()
        pair_values = pd.to_numeric(
            pair_sub["pairwise_agreement"],
            errors="coerce",
        ).dropna()

        if len(pair_values) > 0:
            mean_pairwise = float(pair_values.mean())
            min_pairwise = float(pair_values.min())
            max_pairwise = float(pair_values.max())
        else:
            mean_pairwise = min_pairwise = max_pairwise = ""

        invalid_count = pd.to_numeric(
            sub["invalid_count"],
            errors="coerce",
        ).fillna(0).sum()

        rows.append(
            {
                "temperature": temp,
                "n_complete_runs": len(sub),
                "accuracy_mean": round(mean_acc, 6) if mean_acc != "" else "",
                "accuracy_mean_%": percent(mean_acc) if mean_acc != "" else "",
                "accuracy_sd": round(sd_acc, 6) if sd_acc != "" else "",
                "accuracy_sd_percentage_points": round(sd_acc * 100, 2)
                if sd_acc != "" else "",
                "accuracy_min": round(min_acc, 6) if min_acc != "" else "",
                "accuracy_max": round(max_acc, 6) if max_acc != "" else "",
                "accuracy_min_max_%": f"{percent(min_acc)}–{percent(max_acc)}"
                if min_acc != "" else "",
                "total_invalid_count": int(invalid_count),
                "mean_within_temperature_pairwise_agreement": round(mean_pairwise, 6)
                if mean_pairwise != "" else "",
                "mean_within_temperature_pairwise_agreement_%": percent(mean_pairwise)
                if mean_pairwise != "" else "",
                "within_temperature_pairwise_agreement_range_%": (
                    f"{percent(min_pairwise)}–{percent(max_pairwise)}"
                    if min_pairwise != ""
                    else ""
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Selected configuration and report
# ============================================================

def build_selected_configuration_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "item": "Final selected pipeline",
                "selected_value": FINAL_SELECTED_CONFIG["pipeline"],
                "reason": "Selected from staged ablation and validation experiments.",
            },
            {
                "item": "top_k",
                "selected_value": FINAL_SELECTED_CONFIG["top_k"],
                "reason": "Selected from top-k sensitivity analysis.",
            },
            {
                "item": "candidate_top_k",
                "selected_value": FINAL_SELECTED_CONFIG["candidate_top_k"],
                "reason": "Used for candidate recall before final evidence selection.",
            },
            {
                "item": "similarity threshold",
                "selected_value": FINAL_SELECTED_CONFIG["threshold"],
                "reason": "Selected from threshold sensitivity analysis.",
            },
            {
                "item": "temperature",
                "selected_value": FINAL_SELECTED_CONFIG["temperature"],
                "reason": "Selected to support deterministic and reproducible generation.",
            },
            {
                "item": "reranker",
                "selected_value": FINAL_SELECTED_CONFIG["reranker"],
                "reason": "Selected based on validation comparison.",
            },
        ]
    )


def build_markdown_report(
    main_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    temp_group_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines: List[str] = []

    lines.append("# Ablation and Sensitivity Summary")
    lines.append("")
    lines.append(f"Generated at: {now_iso()}")
    lines.append("")

    lines.append("## Main ablation results")
    lines.append("")
    lines.append(df_to_markdown(main_df))
    lines.append("")

    lines.append("## Top-k sensitivity")
    lines.append("")
    lines.append(df_to_markdown(topk_df))
    lines.append("")

    lines.append("## Similarity threshold sensitivity")
    lines.append("")
    lines.append(df_to_markdown(threshold_df))
    lines.append("")

    lines.append("## Temperature stability summary")
    lines.append("")
    lines.append(df_to_markdown(temp_group_df))
    lines.append("")

    lines.append("## Final selected configuration")
    lines.append("")
    lines.append(df_to_markdown(selected_df))
    lines.append("")

    (output_dir / "summary_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def save_excel_workbook(
    output_dir: Path,
    main_df: pd.DataFrame,
    topk_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    temp_run_df: pd.DataFrame,
    temp_group_df: pd.DataFrame,
    temp_pairwise_df: pd.DataFrame,
    selected_df: pd.DataFrame,
) -> None:
    xlsx_path = output_dir / "summary_results.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        selected_df.to_excel(writer, sheet_name="Selected config", index=False)
        main_df.to_excel(writer, sheet_name="Main ablation", index=False)
        topk_df.to_excel(writer, sheet_name="TopK sensitivity", index=False)
        threshold_df.to_excel(writer, sheet_name="Threshold", index=False)
        temp_group_df.to_excel(writer, sheet_name="Temp summary", index=False)
        temp_run_df.to_excel(writer, sheet_name="Temp runs", index=False)
        temp_pairwise_df.to_excel(writer, sheet_name="Temp agreement", index=False)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize ablation and sensitivity results."
    )

    parser.add_argument(
        "--eval_dir",
        type=str,
        default=DEFAULT_EVAL_DIR,
        help="Evaluation output directory.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Summary output directory.",
    )

    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    print("=" * 100)
    print("Summarizing ablation and sensitivity results")
    print("=" * 100)
    print("Eval dir:", eval_dir)
    print("Output dir:", output_dir)
    print("=" * 100)

    main_df = build_main_ablation_table(eval_dir)
    topk_df = build_topk_table(eval_dir)
    threshold_df = build_threshold_table(eval_dir)

    temp_run_df = build_temperature_run_table(eval_dir)
    temp_answer_df = build_temperature_answer_matrix(eval_dir)
    temp_pairwise_df = build_within_temperature_pairwise_table(temp_answer_df)
    temp_group_df = build_temperature_group_summary(temp_run_df, temp_pairwise_df)

    selected_df = build_selected_configuration_table()

    save_table(main_df, output_dir, "01_main_ablation_results")
    save_table(topk_df, output_dir, "02_topk_sensitivity")
    save_table(threshold_df, output_dir, "03_threshold_sensitivity")
    save_table(temp_group_df, output_dir, "04_temperature_stability_summary")
    save_table(temp_run_df, output_dir, "04a_temperature_run_level")
    save_table(temp_pairwise_df, output_dir, "04b_temperature_within_pairwise_agreement")
    save_table(selected_df, output_dir, "05_selected_configuration")

    build_markdown_report(
        main_df=main_df,
        topk_df=topk_df,
        threshold_df=threshold_df,
        temp_group_df=temp_group_df,
        selected_df=selected_df,
        output_dir=output_dir,
    )

    save_excel_workbook(
        output_dir=output_dir,
        main_df=main_df,
        topk_df=topk_df,
        threshold_df=threshold_df,
        temp_run_df=temp_run_df,
        temp_group_df=temp_group_df,
        temp_pairwise_df=temp_pairwise_df,
        selected_df=selected_df,
    )

    manifest = {
        "generated_at": now_iso(),
        "script": "src/06_summarize_results.py",
        "eval_dir": str(eval_dir),
        "output_dir": str(output_dir),
        "final_selected_configuration": FINAL_SELECTED_CONFIG,
        "main_ablation_runs": MAIN_ABLATION_RUNS,
        "topk_runs": TOPK_RUNS,
        "threshold_runs": THRESHOLD_RUNS,
        "temperature_runs": TEMPERATURE_RUNS,
        "outputs": [
            "summary_results.xlsx",
            "summary_report.md",
            "01_main_ablation_results.csv",
            "02_topk_sensitivity.csv",
            "03_threshold_sensitivity.csv",
            "04_temperature_stability_summary.csv",
            "04a_temperature_run_level.csv",
            "04b_temperature_within_pairwise_agreement.csv",
            "05_selected_configuration.csv",
        ],
    }

    write_json(output_dir / "analysis_manifest.json", manifest)

    print("\n[OK] Summary completed.")
    print("Output folder:")
    print(output_dir)
    print("\nRecommended files:")
    print("  summary_results.xlsx")
    print("  summary_report.md")
    print("  05_selected_configuration.csv")
    print("=" * 100)


if __name__ == "__main__":
    main()