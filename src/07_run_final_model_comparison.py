# -*- coding: utf-8 -*-
"""
07_run_final_model_comparison.py

Run final MCQ model comparison after the RAG configuration has been selected.

This script runs five final systems on the same MCQ test set:

1. StomaChat final system
   - Structure-preserving RAG
   - Section expansion
   - BGE-M3 + FAISS
   - top_k = 10
   - threshold = None
   - temperature = 0.0

2. DeepSeek-V4-Pro without RAG
3. Gemini-2.5-Flash without RAG
4. ChatGPT-4o without RAG
5. Qwen-Max without RAG

The child evaluation script is:
    src/04_run_mcq_evaluation.py

"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv


# ============================================================
# Default paths and final configuration
# ============================================================

EVAL_SCRIPT = "src/04_run_mcq_evaluation.py"

DEFAULT_INPUT_PATH = "data_examples/sample_mcq_questions.jsonl"
DEFAULT_EVAL_DIR = "outputs_example/eval"
DEFAULT_OUTPUT_DIR = "outputs_example/final_model_comparison"

FINAL_RAG_CONFIG = {
    "pipeline": "Structure-preserving RAG with section expansion",
    "base_generation_model": "DeepSeek-V4-Pro",
    "retrieval_mode": "section",
    "embedding_model": "BAAI/bge-m3",
    "index_type": "FAISS IndexFlatIP over L2-normalized embeddings",
    "similarity_metric": "cosine similarity",
    "top_k": 10,
    "candidate_top_k": 10,
    "threshold": "None",
    "temperature": 0.0,
    "section_expansion": "Yes",
    "reranker": "No",
}

RUN_CONFIGS = [
    {
        "label": "StomaChat final system",
        "short_name": "stomachat_final",
        "run_name": "final_stomachat_rag_top10_no_threshold_temp0",
        "mode": "rag",
        "retrieval_mode": "section",
        "temperature": 0.0,
        "top_k": 10,
        "candidate_top_k": 10,
        "threshold": None,
        "pipeline": "Structure-preserving RAG with section expansion",
        "env_prefixes": ["DEEPSEEK", "LLM"],
    },
    {
        "label": "DeepSeek-V4-Pro without RAG",
        "short_name": "deepseek_v4_pro_no_rag",
        "run_name": "final_deepseek_v4_pro_no_rag_temp0",
        "mode": "no_rag",
        "retrieval_mode": "none",
        "temperature": 0.0,
        "top_k": "",
        "candidate_top_k": "",
        "threshold": "",
        "pipeline": "No retrieval",
        "env_prefixes": ["DEEPSEEK", "LLM"],
    },
    {
        "label": "Gemini-2.5-Flash without RAG",
        "short_name": "gemini_25_flash_no_rag",
        "run_name": "final_gemini_25_flash_no_rag_temp0",
        "mode": "no_rag",
        "retrieval_mode": "none",
        "temperature": 0.0,
        "top_k": "",
        "candidate_top_k": "",
        "threshold": "",
        "pipeline": "No retrieval",
        "env_prefixes": ["GEMINI", "LLM"],
    },
    {
        "label": "ChatGPT-4o without RAG",
        "short_name": "chatgpt_gpt4o_no_rag",
        "run_name": "final_chatgpt_gpt4o_no_rag_temp0",
        "mode": "no_rag",
        "retrieval_mode": "none",
        "temperature": 0.0,
        "top_k": "",
        "candidate_top_k": "",
        "threshold": "",
        "pipeline": "No retrieval",
        "env_prefixes": ["OPENAI", "LLM"],
    },
    {
        "label": "Qwen-Max without RAG",
        "short_name": "qwen_max_no_rag",
        "run_name": "final_qwen_max_no_rag_temp0",
        "mode": "no_rag",
        "retrieval_mode": "none",
        "temperature": 0.0,
        "top_k": "",
        "candidate_top_k": "",
        "threshold": "",
        "pipeline": "No retrieval",
        "env_prefixes": ["QWEN", "LLM"],
    },
]


# ============================================================
# Basic IO
# ============================================================

def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def append_log(output_dir: Path, text: str, end: str = "\n") -> None:
    ensure_dir(output_dir)

    with (output_dir / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(text)

        if end:
            f.write(end)


def log_line(output_dir: Path, text: str) -> None:
    append_log(output_dir, f"[{now_str()}] {text}")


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


def count_input_questions(input_path: Path) -> int:
    return len(read_jsonl(input_path))


def load_predictions_csv(run_dir: Path) -> pd.DataFrame:
    pred_path = run_dir / "predictions.csv"

    if not pred_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(pred_path)
    except Exception:
        return pd.DataFrame()


def prediction_count(run_dir: Path) -> int:
    return len(load_predictions_csv(run_dir))


def run_is_complete(run_dir: Path, expected_n: int) -> bool:
    pred_path = run_dir / "predictions.csv"

    if not pred_path.exists():
        return False

    try:
        pred_n = len(pd.read_csv(pred_path))
    except Exception:
        return False

    if pred_n < expected_n:
        return False

    summary_path = run_dir / "summary.json"

    if summary_path.exists():
        summary = read_json(summary_path)
        n = summary.get("n", pred_n)

        try:
            return int(n) >= int(expected_n)
        except Exception:
            return True

    return True


# ============================================================
# Per-model environment mapping
# ============================================================

def get_env_from_prefixes(prefixes: List[str], key: str) -> str:
    """
    Read environment variables using a list of prefixes.

    Example:
        prefixes = ["CHATGPT", "OPENAI", "LLM"]
        key = "MODEL"

    The function checks:
        CHATGPT_MODEL
        OPENAI_MODEL
        LLM_MODEL

    and returns the first non-empty value.
    """
    for prefix in prefixes:
        env_name = f"{prefix}_{key}"
        value = os.getenv(env_name, "").strip()

        if value:
            return value

    return ""


def get_env_source_name(prefixes: List[str], key: str) -> str:
    for prefix in prefixes:
        env_name = f"{prefix}_{key}"
        value = os.getenv(env_name, "").strip()

        if value:
            return env_name

    return ""


def build_child_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    """
    Build per-run environment variables.

    The child script 04_run_mcq_evaluation.py reads:
        LLM_API_KEY
        LLM_BASE_URL
        LLM_MODEL

    This wrapper maps model-specific variables such as:
        DEEPSEEK_API_KEY
        DEEPSEEK_BASE_URL
        DEEPSEEK_MODEL

    into the generic variables expected by the child script.
    """
    env = os.environ.copy()

    prefixes = cfg.get("env_prefixes", ["LLM"])

    api_key = get_env_from_prefixes(prefixes, "API_KEY")
    base_url = get_env_from_prefixes(prefixes, "BASE_URL")
    model_name = get_env_from_prefixes(prefixes, "MODEL")

    if not api_key:
        checked = ", ".join([f"{p}_API_KEY" for p in prefixes])
        raise EnvironmentError(
            f"Missing API key for {cfg['label']}. Checked: {checked}"
        )

    if not model_name:
        checked = ", ".join([f"{p}_MODEL" for p in prefixes])
        raise EnvironmentError(
            f"Missing model name for {cfg['label']}. Checked: {checked}"
        )

    env["LLM_API_KEY"] = api_key
    env["LLM_MODEL"] = model_name

    if base_url:
        env["LLM_BASE_URL"] = base_url

    return env


def validate_model_environment(run_configs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    missing_messages: List[str] = []

    for cfg in run_configs:
        prefixes = cfg.get("env_prefixes", ["LLM"])

        api_key = get_env_from_prefixes(prefixes, "API_KEY")
        base_url = get_env_from_prefixes(prefixes, "BASE_URL")
        model_name = get_env_from_prefixes(prefixes, "MODEL")

        api_key_source = get_env_source_name(prefixes, "API_KEY")
        base_url_source = get_env_source_name(prefixes, "BASE_URL")
        model_source = get_env_source_name(prefixes, "MODEL")

        if not api_key:
            missing_messages.append(
                f"{cfg['label']}: missing one of "
                f"{', '.join([p + '_API_KEY' for p in prefixes])}"
            )

        if not model_name:
            missing_messages.append(
                f"{cfg['label']}: missing one of "
                f"{', '.join([p + '_MODEL' for p in prefixes])}"
            )

        rows.append(
            {
                "model": cfg["label"],
                "short_name": cfg["short_name"],
                "env_prefixes": ", ".join(prefixes),
                "api_key_source": api_key_source,
                "base_url_source": base_url_source,
                "model_source": model_source,
                "model_name": model_name,
                "has_api_key": bool(api_key),
                "has_base_url": bool(base_url),
                "has_model_name": bool(model_name),
            }
        )

    if missing_messages:
        message = "Model API environment variables are incomplete:\n"
        message += "\n".join([f"  - {x}" for x in missing_messages])
        raise EnvironmentError(message)

    return pd.DataFrame(rows)


# ============================================================
# Summary extraction
# ============================================================

def extract_accuracy_from_predictions(df: pd.DataFrame) -> Tuple[Any, Any, Any]:
    if df.empty:
        return "", "", ""

    n = len(df)

    if "is_correct" in df.columns:
        try:
            correct = int(df["is_correct"].astype(bool).sum())
            return n, correct, correct / n
        except Exception:
            pass

    if "correct" in df.columns:
        try:
            correct = int(df["correct"].astype(bool).sum())
            return n, correct, correct / n
        except Exception:
            pass

    return n, "", ""


def count_invalid_predictions(df: pd.DataFrame) -> Any:
    if df.empty:
        return ""

    if "prediction_valid" in df.columns:
        try:
            return int((~df["prediction_valid"].astype(bool)).sum())
        except Exception:
            pass

    pred_col = None

    for col in [
        "predicted_answer",
        "predicted_option",
        "predicted_choice",
        "prediction",
        "model_answer",
    ]:
        if col in df.columns:
            pred_col = col
            break

    if pred_col is None:
        return ""

    valid_letters = {"A", "B", "C", "D", "E"}

    def _valid(x: Any) -> bool:
        if pd.isna(x):
            return False

        return str(x).strip().upper() in valid_letters

    return int((~df[pred_col].apply(_valid)).sum())


def extract_retrieval_stats(run_dir: Path) -> Dict[str, Any]:
    log_path = run_dir / "retrieval_log.jsonl"

    empty = {
        "retrieval_failed_count": "",
        "retrieval_failed_rate": "",
        "mean_top1_score": "",
        "median_top1_score": "",
        "mean_n_evidence_used": "",
        "median_n_evidence_used": "",
    }

    if not log_path.exists():
        return empty

    rows = read_jsonl(log_path)

    if not rows:
        return empty

    failed_count = 0
    top1_scores: List[float] = []
    evidence_used: List[float] = []

    for row in rows:
        info = row.get("retrieval_info", row)

        if not isinstance(info, dict):
            continue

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

    n = len(rows)

    return {
        "retrieval_failed_count": failed_count,
        "retrieval_failed_rate": round(failed_count / n, 6) if n else "",
        "mean_top1_score": round(float(pd.Series(top1_scores).mean()), 6)
        if top1_scores else "",
        "median_top1_score": round(float(pd.Series(top1_scores).median()), 6)
        if top1_scores else "",
        "mean_n_evidence_used": round(float(pd.Series(evidence_used).mean()), 6)
        if evidence_used else "",
        "median_n_evidence_used": round(float(pd.Series(evidence_used).median()), 6)
        if evidence_used else "",
    }


def load_run_summary(eval_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    run_name = cfg["run_name"]
    run_dir = eval_dir / run_name

    summary = read_json(run_dir / "summary.json")
    pred_df = load_predictions_csv(run_dir)

    n = summary.get("n")
    correct = summary.get("correct")
    accuracy = summary.get("accuracy")

    if n is None or correct is None or accuracy is None:
        n2, correct2, accuracy2 = extract_accuracy_from_predictions(pred_df)

        n = n if n is not None else n2
        correct = correct if correct is not None else correct2
        accuracy = accuracy if accuracy is not None else accuracy2

    invalid_count = count_invalid_predictions(pred_df)
    retrieval = extract_retrieval_stats(run_dir)

    if n in [None, ""]:
        return {
            "model": cfg["label"],
            "short_name": cfg["short_name"],
            "run_name": run_name,
            "status": "missing",
            "n": "",
            "correct": "",
            "accuracy": "",
            "accuracy_%": "",
            "95%CI_%": "",
            "invalid_prediction_count": invalid_count,
            "pipeline": cfg["pipeline"],
            "mode": cfg["mode"],
            "retrieval_mode": cfg["retrieval_mode"],
            "temperature": cfg["temperature"],
            "top_k": cfg["top_k"],
            "candidate_top_k": cfg["candidate_top_k"],
            "threshold": cfg["threshold"],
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
        "model": cfg["label"],
        "short_name": cfg["short_name"],
        "run_name": run_name,
        "status": "complete",
        "n": n,
        "correct": correct,
        "accuracy": round(float(accuracy), 6) if accuracy not in [None, ""] else "",
        "accuracy_%": percent(accuracy) if accuracy not in [None, ""] else "",
        "95%CI_%": ci_text,
        "invalid_prediction_count": invalid_count,
        "pipeline": cfg["pipeline"],
        "mode": cfg["mode"],
        "retrieval_mode": cfg["retrieval_mode"],
        "temperature": cfg["temperature"],
        "top_k": cfg["top_k"],
        "candidate_top_k": cfg["candidate_top_k"],
        "threshold": "None" if cfg["threshold"] is None else cfg["threshold"],
        **retrieval,
    }


def build_current_summary(eval_dir: Path) -> pd.DataFrame:
    rows = [
        load_run_summary(eval_dir, cfg)
        for cfg in RUN_CONFIGS
    ]

    return pd.DataFrame(rows)


# ============================================================
# Question-level detail table
# ============================================================

def parse_options_cell(x: Any) -> Dict[str, str]:
    if isinstance(x, dict):
        return {str(k): str(v) for k, v in x.items()}

    if pd.isna(x):
        return {}

    s = str(x).strip()

    if not s:
        return {}

    try:
        obj = json.loads(s)

        if isinstance(obj, dict):
            return {str(k): str(v) for k, v in obj.items()}
    except Exception:
        pass

    return {}


def normalize_bool(x: Any) -> Any:
    if isinstance(x, bool):
        return x

    if pd.isna(x):
        return ""

    s = str(x).strip().lower()

    if s in {"true", "1", "yes", "y", "t"}:
        return True

    if s in {"false", "0", "no", "n", "f"}:
        return False

    return x


def prepare_prediction_detail_df(
    eval_dir: Path,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    run_dir = eval_dir / cfg["run_name"]
    df = load_predictions_csv(run_dir)

    if df.empty:
        return pd.DataFrame()

    df = df.copy()

    if "question_id" not in df.columns:
        df["question_id"] = [f"Q{i + 1:04d}" for i in range(len(df))]

    base_cols = [
        "question_id",
        "chapter",
        "split_category",
        "coarse_category",
        "question_focus",
        "question",
        "options",
        "answer",
        "gold_answer",
    ]

    for col in base_cols:
        if col not in df.columns:
            df[col] = ""

    df["gold_answer_final"] = df["gold_answer"]
    mask_empty_gold = df["gold_answer_final"].astype(str).str.strip() == ""

    df.loc[mask_empty_gold, "gold_answer_final"] = df.loc[mask_empty_gold, "answer"]

    option_dicts = df["options"].apply(parse_options_cell)

    for letter in ["A", "B", "C", "D", "E"]:
        df[f"option_{letter}"] = option_dicts.apply(lambda d: d.get(letter, ""))

    short = cfg["short_name"]

    if "predicted_answer" in df.columns:
        predicted_answer = df["predicted_answer"]
    else:
        predicted_answer = ""

    if "is_correct" in df.columns:
        is_correct = df["is_correct"].apply(normalize_bool)
    else:
        is_correct = ""

    if "prediction_valid" in df.columns:
        prediction_valid = df["prediction_valid"].apply(normalize_bool)
    else:
        prediction_valid = ""

    detail = pd.DataFrame(
        {
            "question_id": df["question_id"].astype(str),
            "chapter": df["chapter"],
            "split_category": df["split_category"],
            "coarse_category": df["coarse_category"],
            "question_focus": df["question_focus"],
            "question": df["question"],
            "option_A": df["option_A"],
            "option_B": df["option_B"],
            "option_C": df["option_C"],
            "option_D": df["option_D"],
            "option_E": df["option_E"],
            "gold_answer": df["gold_answer_final"],
            f"{short}_predicted_answer": predicted_answer,
            f"{short}_is_correct": is_correct,
            f"{short}_prediction_valid": prediction_valid,
            f"{short}_confidence": df.get("prediction_confidence", ""),
            f"{short}_reason": df.get("prediction_reason", ""),
            f"{short}_run_name": cfg["run_name"],
        }
    )

    if cfg["mode"] == "rag":
        detail[f"{short}_top1_score"] = df.get("top1_score", "")
        detail[f"{short}_retrieval_failed"] = (
            df.get("retrieval_failed", "").apply(normalize_bool)
            if "retrieval_failed" in df.columns
            else ""
        )
        detail[f"{short}_n_evidence_used"] = df.get("n_evidence_used", "")

    return detail


def build_question_level_detail_table(eval_dir: Path) -> pd.DataFrame:
    merged: Optional[pd.DataFrame] = None

    base_question_cols = [
        "question_id",
        "chapter",
        "split_category",
        "coarse_category",
        "question_focus",
        "question",
        "option_A",
        "option_B",
        "option_C",
        "option_D",
        "option_E",
        "gold_answer",
    ]

    for cfg in RUN_CONFIGS:
        detail = prepare_prediction_detail_df(eval_dir, cfg)

        if detail.empty:
            continue

        if merged is None:
            merged = detail
        else:
            model_specific_cols = [
                c for c in detail.columns
                if c not in base_question_cols
            ]

            merged = pd.merge(
                merged,
                detail[["question_id"] + model_specific_cols],
                on="question_id",
                how="outer",
            )

    if merged is None:
        return pd.DataFrame()

    return merged.sort_values("question_id").reset_index(drop=True)


# ============================================================
# Run child evaluation
# ============================================================

def build_child_command(
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    force: bool,
) -> List[str]:
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--input_path",
        str(args.input_path),
        "--output_dir",
        str(args.eval_dir),
        "--run_name",
        cfg["run_name"],
        "--mode",
        cfg["mode"],
        "--temperature",
        str(cfg["temperature"]),
        "--max_retries",
        str(args.api_max_retries),
        "--timeout_seconds",
        str(args.timeout_seconds),
    ]

    if cfg["mode"] == "rag":
        cmd.extend(
            [
                "--retrieval_mode",
                str(cfg["retrieval_mode"]),
                "--top_k",
                str(cfg["top_k"]),
                "--candidate_top_k",
                str(cfg["candidate_top_k"]),
                "--index_path",
                str(args.index_path),
                "--metadata_path",
                str(args.metadata_path),
                "--all_nodes_path",
                str(args.all_nodes_path),
                "--embedding_model_name",
                str(args.embedding_model_name),
                "--max_evidence_chars",
                str(args.max_evidence_chars),
                "--section_max_chars",
                str(args.section_max_chars),
                "--section_max_siblings",
                str(args.section_max_siblings),
                "--failed_retrieval_policy",
                str(args.failed_retrieval_policy),
            ]
        )

        if cfg["threshold"] is not None:
            cmd.extend(["--threshold", str(cfg["threshold"])])

    if args.use_fp16:
        cmd.append("--use_fp16")

    if args.max_questions is not None:
        cmd.extend(["--max_questions", str(args.max_questions)])

    if args.save_prompts:
        cmd.append("--save_prompts")

    if force:
        cmd.append("--force")

    return cmd


def run_child_process(
    cmd: List[str],
    output_dir: Path,
    child_env: Dict[str, str],
) -> int:
    append_log(output_dir, "\n" + "=" * 100)
    append_log(output_dir, f"[{now_str()}] Running command:")
    append_log(output_dir, " ".join(cmd))
    append_log(output_dir, "=" * 100)

    append_log(
        output_dir,
        f"[{now_str()}] Child LLM_MODEL: {child_env.get('LLM_MODEL', '')}",
    )

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=child_env,
    )

    assert process.stdout is not None

    for line in process.stdout:
        print(line, end="")
        append_log(output_dir, line, end="")

    return_code = process.wait()

    append_log(output_dir, f"\n[{now_str()}] Child process return code: {return_code}")

    return return_code


def run_one_model_with_retry(
    cfg: Dict[str, Any],
    args: argparse.Namespace,
    eval_dir: Path,
    report_dir: Path,
    expected_n: int,
) -> None:
    run_dir = eval_dir / cfg["run_name"]
    target_n = args.max_questions if args.max_questions is not None else expected_n

    if run_is_complete(run_dir, target_n) and not args.force:
        msg = (
            f"[SKIP] {cfg['label']} already complete: "
            f"{prediction_count(run_dir)}/{target_n}"
        )
        print(msg)
        log_line(report_dir, msg)
        return

    current_force = args.force

    for attempt in range(1, args.run_max_retries + 1):
        print("\n" + "=" * 100)
        print(f"Run: {cfg['label']}")
        print(f"Attempt: {attempt}/{args.run_max_retries}")
        print(f"Run name: {cfg['run_name']}")
        print("=" * 100)

        log_line(
            report_dir,
            f"Start {cfg['label']} attempt {attempt}/{args.run_max_retries}",
        )

        cmd = build_child_command(
            cfg=cfg,
            args=args,
            force=current_force,
        )

        child_env = build_child_env(cfg)

        return_code = run_child_process(
            cmd=cmd,
            output_dir=report_dir,
            child_env=child_env,
        )

        current_force = False

        completed = run_is_complete(run_dir, target_n)
        current_count = prediction_count(run_dir)

        if return_code == 0 and completed:
            msg = f"[DONE] {cfg['label']} complete: {current_count}/{target_n}"
            print(msg)
            log_line(report_dir, msg)
            return

        if return_code == 0 and not completed:
            msg = (
                f"[WARN] {cfg['label']} returned 0 but incomplete: "
                f"{current_count}/{target_n}."
            )
        else:
            msg = (
                f"[WARN] {cfg['label']} failed or interrupted. "
                f"return_code={return_code}, progress={current_count}/{target_n}"
            )

        print(msg)
        log_line(report_dir, msg)

        if attempt < args.run_max_retries:
            print(f"Sleep {args.retry_wait_seconds}s before retry...")
            time.sleep(args.retry_wait_seconds)

    raise RuntimeError(
        f"{cfg['label']} did not complete after {args.run_max_retries} retries."
    )


# ============================================================
# Reports
# ============================================================

def build_selected_configuration_report(output_dir: Path) -> None:
    lines = []

    lines.append("# Selected final StomaChat configuration")
    lines.append("")
    lines.append(f"Generated at: {now_iso()}")
    lines.append("")
    lines.append("| item | value |")
    lines.append("|---|---|")

    for key, value in FINAL_RAG_CONFIG.items():
        lines.append(f"| {key} | {value} |")

    lines.append("")

    (output_dir / "03_selected_final_configuration.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def build_test_markdown_report(
    summary_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    env_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines = []

    lines.append("# Final model comparison report")
    lines.append("")
    lines.append(f"Generated at: {now_iso()}")
    lines.append("")

    lines.append("## Included systems")
    lines.append("")
    lines.append(
        "The final comparison included the locked StomaChat RAG system and "
        "four no-retrieval LLM baselines. All systems answered the same MCQ set."
    )
    lines.append("")

    lines.append("## Model summary")
    lines.append("")
    lines.append(df_to_markdown(summary_df))
    lines.append("")

    lines.append("## API environment mapping")
    lines.append("")
    lines.append(
        "The table below reports environment variable names used for each model. "
        "Actual API keys are not written to the output files."
    )
    lines.append("")
    lines.append(df_to_markdown(env_df))
    lines.append("")

    lines.append("## Selected StomaChat configuration")
    lines.append("")
    lines.append(
        "The StomaChat final system used structure-preserving RAG with section expansion, "
        "BGE-M3 embeddings, FAISS retrieval, top_k=10, threshold=None, and temperature=0.0."
    )
    lines.append("")

    lines.append("## Question-level detail table")
    lines.append("")
    lines.append(
        f"The question-level table contains {len(detail_df)} rows and is saved as "
        "`02_question_level_details.csv`."
    )
    lines.append("")

    (output_dir / "04_final_model_comparison_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def save_excel_workbook(
    output_dir: Path,
    summary_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    env_df: pd.DataFrame,
) -> None:
    xlsx_path = output_dir / "00_final_model_comparison_results.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Model summary", index=False)
        detail_df.to_excel(writer, sheet_name="Question details", index=False)
        env_df.to_excel(writer, sheet_name="Environment mapping", index=False)

        selected_df = pd.DataFrame(
            [{"item": key, "value": value} for key, value in FINAL_RAG_CONFIG.items()]
        )
        selected_df.to_excel(writer, sheet_name="Selected config", index=False)


def save_all_outputs(
    eval_dir: Path,
    report_dir: Path,
    env_df: Optional[pd.DataFrame] = None,
) -> None:
    summary_df = build_current_summary(eval_dir)
    detail_df = build_question_level_detail_table(eval_dir)

    if env_df is None:
        env_df = pd.DataFrame()

    save_table(summary_df, report_dir, "01_model_summary")

    detail_df.to_csv(
        report_dir / "02_question_level_details.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if not env_df.empty:
        save_table(env_df, report_dir, "05_environment_mapping")

    build_selected_configuration_report(report_dir)
    build_test_markdown_report(summary_df, detail_df, env_df, report_dir)
    save_excel_workbook(report_dir, summary_df, detail_df, env_df)

    manifest = {
        "generated_at": now_iso(),
        "script": "src/07_run_final_model_comparison.py",
        "run_configs": [
            {
                "label": cfg["label"],
                "short_name": cfg["short_name"],
                "run_name": cfg["run_name"],
                "mode": cfg["mode"],
                "retrieval_mode": cfg["retrieval_mode"],
                "pipeline": cfg["pipeline"],
                "temperature": cfg["temperature"],
                "top_k": cfg["top_k"],
                "candidate_top_k": cfg["candidate_top_k"],
                "threshold": cfg["threshold"],
                "env_prefixes": cfg["env_prefixes"],
            }
            for cfg in RUN_CONFIGS
        ],
        "final_rag_config": FINAL_RAG_CONFIG,
        "outputs": [
            "00_final_model_comparison_results.xlsx",
            "01_model_summary.csv",
            "01_model_summary.md",
            "02_question_level_details.csv",
            "03_selected_final_configuration.md",
            "04_final_model_comparison_report.md",
            "05_environment_mapping.csv",
            "05_environment_mapping.md",
            "run_log.txt",
            "analysis_manifest.json",
        ],
    }

    write_json(report_dir / "analysis_manifest.json", manifest)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run final comparison among StomaChat and no-RAG LLM baselines."
    )

    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Input MCQ JSONL path.",
    )

    parser.add_argument(
        "--eval_dir",
        type=str,
        default=DEFAULT_EVAL_DIR,
        help="Base evaluation output directory.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Final comparison report output directory.",
    )

    parser.add_argument(
        "--index_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/faiss_index.bin",
        help="FAISS index path for StomaChat final system.",
    )

    parser.add_argument(
        "--metadata_path",
        type=str,
        default="outputs_example/indexes/bge_m3_faiss/node_metadata.csv",
        help="Node metadata path for StomaChat final system.",
    )

    parser.add_argument(
        "--all_nodes_path",
        type=str,
        default="outputs_example/nodes/knowledge_nodes.csv",
        help="All parsed nodes path for StomaChat final system.",
    )

    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model for StomaChat query encoding.",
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
        help="Maximum sibling nodes in one expanded section package.",
    )

    parser.add_argument(
        "--failed_retrieval_policy",
        type=str,
        default="top1_fallback",
        choices=["top1_fallback", "no_evidence"],
        help="Policy used when no retrieved node passes the threshold.",
    )

    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use fp16 for embedding model inference.",
    )

    parser.add_argument(
        "--max_questions",
        type=int,
        default=None,
        help="Only run the first N pending questions.",
    )

    parser.add_argument(
        "--api_max_retries",
        type=int,
        default=5,
        help="Per-question API max retries passed to evaluation script.",
    )

    parser.add_argument(
        "--timeout_seconds",
        type=int,
        default=90,
        help="Per-question API timeout seconds passed to evaluation script.",
    )

    parser.add_argument(
        "--run_max_retries",
        type=int,
        default=5,
        help="Run-level retries if the child process exits unexpectedly.",
    )

    parser.add_argument(
        "--retry_wait_seconds",
        type=int,
        default=20,
        help="Wait seconds before run-level retry.",
    )

    parser.add_argument(
        "--save_prompts",
        action="store_true",
        help="Save full prompts in predictions.jsonl.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun by passing --force to the child evaluation script.",
    )

    args = parser.parse_args()

    load_dotenv()

    env_df = validate_model_environment(RUN_CONFIGS)

    input_path = Path(args.input_path)
    eval_dir = Path(args.eval_dir)
    report_dir = Path(args.output_dir)

    ensure_dir(report_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not Path(EVAL_SCRIPT).exists():
        raise FileNotFoundError(f"Evaluation script not found: {EVAL_SCRIPT}")

    expected_n = count_input_questions(input_path)

    print("=" * 100)
    print("Final five-model MCQ comparison")
    print("=" * 100)
    print("Input path:", input_path)
    print("Expected questions:", expected_n)
    print("Eval dir:", eval_dir)
    print("Report dir:", report_dir)
    print("")
    print("Runs:")

    for cfg in RUN_CONFIGS:
        print(f"  - {cfg['label']} -> {cfg['run_name']}")

    print("=" * 100)
    print("")
    print("Environment mapping:")
    print(env_df[["model", "model_source", "base_url_source", "has_api_key"]].to_string(index=False))
    print("=" * 100)

    log_line(report_dir, "Final five-model MCQ comparison started")
    log_line(report_dir, f"Input path: {input_path}")
    log_line(report_dir, f"Expected questions: {expected_n}")

    env_df.to_csv(
        report_dir / "05_environment_mapping.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for cfg in RUN_CONFIGS:
        run_one_model_with_retry(
            cfg=cfg,
            args=args,
            eval_dir=eval_dir,
            report_dir=report_dir,
            expected_n=expected_n,
        )

        save_all_outputs(
            eval_dir=eval_dir,
            report_dir=report_dir,
            env_df=env_df,
        )

    save_all_outputs(
        eval_dir=eval_dir,
        report_dir=report_dir,
        env_df=env_df,
    )

    print("\n" + "=" * 100)
    print("[DONE] Final five-model MCQ comparison completed.")
    print("=" * 100)
    print("Report folder:")
    print(report_dir)
    print("\nRecommended files:")
    print("  00_final_model_comparison_results.xlsx")
    print("  01_model_summary.csv")
    print("  02_question_level_details.csv")
    print("  04_final_model_comparison_report.md")
    print("  05_environment_mapping.csv")
    print("=" * 100)

    log_line(report_dir, "Final five-model MCQ comparison completed")


if __name__ == "__main__":
    main()