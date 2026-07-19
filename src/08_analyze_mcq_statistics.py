# -*- coding: utf-8 -*-
"""
08_analyze_mcq_statistics.py

Analyze MCQ results across multiple models.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    from scipy.stats import chi2, binomtest
except Exception as e:
    raise ImportError(
        "This script requires scipy. Please install it with: pip install scipy"
    ) from e


# ============================================================
# Defaults
# ============================================================

DEFAULT_OUTPUT_DIR = "outputs_example/mcq_statistics"
DEFAULT_ALPHA = 0.05

DEFAULT_MODEL_CONFIGS = [
    {
        "label": "StomaChat final system",
        "short_name": "stomachat_final",
        "path": "outputs_example/eval/final_stomachat_rag_top10_no_threshold_temp0/predictions.csv",
        "pipeline": "Structure-preserving RAG with section expansion",
    },
    {
        "label": "DeepSeek-V4-Pro without RAG",
        "short_name": "deepseek_v4_pro_no_rag",
        "path": "outputs_example/eval/final_deepseek_v4_pro_no_rag_temp0/predictions.csv",
        "pipeline": "No retrieval",
    },
    {
        "label": "Gemini-2.5-Flash without RAG",
        "short_name": "gemini_25_flash_no_rag",
        "path": "outputs_example/eval/final_gemini_25_flash_no_rag_temp0/predictions.csv",
        "pipeline": "No retrieval",
    },
    {
        "label": "ChatGPT-4o without RAG",
        "short_name": "chatgpt_gpt4o_no_rag",
        "path": "outputs_example/eval/final_chatgpt_gpt4o_no_rag_temp0/predictions.csv",
        "pipeline": "No retrieval",
    },
    {
        "label": "Qwen-Max without RAG",
        "short_name": "qwen_max_no_rag",
        "path": "outputs_example/eval/final_qwen_max_no_rag_temp0/predictions.csv",
        "pipeline": "No retrieval",
    },
]


# ============================================================
# Basic helpers
# ============================================================

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_text(x: Any) -> str:
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    text = str(x)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("　", " ")
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    return pd.read_csv(path)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)

    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._\n"

    df2 = df.copy()

    for col in df2.columns:
        df2[col] = df2[col].apply(lambda x: "" if pd.isna(x) else str(x))

    cols = list(df2.columns)

    lines: List[str] = []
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


def normalize_bool(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x

    if x is None:
        return None

    try:
        if pd.isna(x):
            return None
    except Exception:
        pass

    s = str(x).strip().lower()

    if s in {"true", "1", "yes", "y", "t"}:
        return True

    if s in {"false", "0", "no", "n", "f"}:
        return False

    return None


def normalize_answer(x: Any) -> str:
    s = clean_text(x).upper()
    match = re.search(r"\b([A-E])\b", s)

    return match.group(1) if match else ""


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0

    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) / n) + (z ** 2 / (4 * n ** 2))) / denom

    return max(0.0, center - margin), min(1.0, center + margin)


def parse_options_cell(x: Any) -> Dict[str, str]:
    if isinstance(x, dict):
        return {str(k): clean_text(v) for k, v in x.items()}

    if x is None:
        return {}

    try:
        if pd.isna(x):
            return {}
    except Exception:
        pass

    s = str(x).strip()

    if not s:
        return {}

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return {str(k): clean_text(v) for k, v in obj.items()}
    except Exception:
        pass

    return {}


def truncate_for_excel(x: Any, max_len: int = 30000) -> Any:
    if isinstance(x, str) and len(x) > max_len:
        return x[:max_len] + " ... [truncated for Excel]"

    return x


def format_p_value(p: float) -> str:
    if p < 0.001:
        return "<0.001"

    return f"{p:.4f}"


def load_model_configs(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None:
        return DEFAULT_MODEL_CONFIGS

    if not path.exists():
        raise FileNotFoundError(f"Model config file not found: {path}")

    obj = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(obj, list):
        configs = obj
    elif isinstance(obj, dict) and isinstance(obj.get("models"), list):
        configs = obj["models"]
    else:
        raise ValueError(
            "Model config must be a list or a JSON object with key 'models'."
        )

    required = ["label", "short_name", "path", "pipeline"]

    for i, cfg in enumerate(configs):
        missing = [c for c in required if c not in cfg]
        if missing:
            raise ValueError(f"Model config #{i} missing fields: {missing}")

    return configs


# ============================================================
# Column detection
# ============================================================

def smart_find_col(
    df: pd.DataFrame,
    candidates: List[str],
    include_keywords: Optional[List[str]] = None,
    exclude_keywords: Optional[List[str]] = None,
) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col

    include_keywords = include_keywords or []
    exclude_keywords = exclude_keywords or []

    scored: List[Tuple[int, str]] = []

    for col in df.columns:
        lower = str(col).lower()

        if include_keywords and not all(k.lower() in lower for k in include_keywords):
            continue

        if exclude_keywords and any(k.lower() in lower for k in exclude_keywords):
            continue

        score = 0

        for k in include_keywords:
            if k.lower() in lower:
                score += 10

        if "final" in lower:
            score += 5

        if "corrected" in lower:
            score += 5

        scored.append((score, col))

    if not scored:
        return None

    scored.sort(reverse=True)

    return scored[0][1]


def detect_columns(df: pd.DataFrame, short_name: str) -> Dict[str, Optional[str]]:
    gold_col = smart_find_col(
        df,
        [
            "gold_answer",
            "gold_answer_final",
            "answer",
            f"{short_name}_gold_answer",
        ],
        include_keywords=["gold"],
        exclude_keywords=["pred", "correct", "reason", "confidence", "raw"],
    )

    if gold_col is None:
        gold_col = smart_find_col(
            df,
            ["answer"],
            include_keywords=["answer"],
            exclude_keywords=[
                "pred",
                "predicted",
                "model",
                "correct",
                "reason",
                "confidence",
                "raw",
                "option",
                "question",
            ],
        )

    pred_col = smart_find_col(
        df,
        [
            "predicted_answer",
            f"{short_name}_predicted_answer",
            "final_predicted_answer",
            "corrected_predicted_answer",
            "final_answer",
            "corrected_answer",
            "prediction",
            "model_answer",
            "pred_answer",
            "selected_option",
            "selected_choice",
        ],
        include_keywords=["pred"],
        exclude_keywords=[
            "gold",
            "correct",
            "valid",
            "reason",
            "confidence",
            "raw",
            "prompt",
            "question",
            "option_a",
            "option_b",
            "option_c",
            "option_d",
            "option_e",
        ],
    )

    if pred_col is None:
        pred_col = smart_find_col(
            df,
            [
                "final_answer",
                "corrected_answer",
                "model_answer",
                "selected_option",
                "selected_choice",
            ],
            include_keywords=["answer"],
            exclude_keywords=[
                "gold",
                "correct",
                "valid",
                "reason",
                "confidence",
                "raw",
                "prompt",
                "question",
                "option_a",
                "option_b",
                "option_c",
                "option_d",
                "option_e",
            ],
        )

    correct_col = smart_find_col(
        df,
        [
            "is_correct",
            f"{short_name}_is_correct",
            "final_is_correct",
            "corrected_is_correct",
        ],
        include_keywords=["correct"],
        exclude_keywords=[
            "correction_log",
            "corrected_answer",
            "expected_correct",
            "n_correct",
            "correct_count",
        ],
    )

    valid_col = smart_find_col(
        df,
        [
            "prediction_valid",
            f"{short_name}_prediction_valid",
        ],
        include_keywords=["valid"],
        exclude_keywords=["invalid_count"],
    )

    confidence_col = smart_find_col(
        df,
        [
            "prediction_confidence",
            f"{short_name}_confidence",
            "confidence",
        ],
        include_keywords=["confidence"],
        exclude_keywords=[],
    )

    reason_col = smart_find_col(
        df,
        [
            "prediction_reason",
            f"{short_name}_reason",
            "reason",
        ],
        include_keywords=["reason"],
        exclude_keywords=["raw"],
    )

    run_name_col = smart_find_col(
        df,
        [
            "run_name",
            f"{short_name}_run_name",
        ],
        include_keywords=["run"],
        exclude_keywords=[],
    )

    return {
        "gold": gold_col,
        "pred": pred_col,
        "correct": correct_col,
        "valid": valid_col,
        "confidence": confidence_col,
        "reason": reason_col,
        "run_name": run_name_col,
    }


# ============================================================
# Prediction extraction
# ============================================================

def build_base_question_table(reference_df: pd.DataFrame) -> pd.DataFrame:
    df = reference_df.copy()

    if "question_id" not in df.columns:
        df["question_id"] = [f"Q{i + 1:04d}" for i in range(len(df))]

    for col in [
        "chapter",
        "split_category",
        "coarse_category",
        "question_focus",
        "question",
        "options",
        "answer",
        "gold_answer",
        "option_A",
        "option_B",
        "option_C",
        "option_D",
        "option_E",
    ]:
        if col not in df.columns:
            df[col] = ""

    gold = df["gold_answer"].copy() if "gold_answer" in df.columns else pd.Series([""] * len(df))
    gold_empty = gold.astype(str).str.strip() == ""

    if "answer" in df.columns:
        gold.loc[gold_empty] = df.loc[gold_empty, "answer"]

    option_dicts = df["options"].apply(parse_options_cell)

    for letter in ["A", "B", "C", "D", "E"]:
        col = f"option_{letter}"

        if col not in df.columns or df[col].astype(str).str.strip().eq("").all():
            df[col] = option_dicts.apply(lambda d, L=letter: d.get(L, ""))

    base = pd.DataFrame(
        {
            "question_id": df["question_id"].astype(str),
            "chapter": df["chapter"].apply(clean_text),
            "split_category": df["split_category"].apply(clean_text),
            "coarse_category": df["coarse_category"].apply(clean_text),
            "question_focus": df["question_focus"].apply(clean_text),
            "question": df["question"].apply(clean_text),
            "option_A": df["option_A"].apply(clean_text),
            "option_B": df["option_B"].apply(clean_text),
            "option_C": df["option_C"].apply(clean_text),
            "option_D": df["option_D"].apply(clean_text),
            "option_E": df["option_E"].apply(clean_text),
            "gold_answer": gold.apply(normalize_answer),
        }
    )

    return base.sort_values("question_id").reset_index(drop=True)


def extract_one_model_details(cfg: Dict[str, Any]) -> pd.DataFrame:
    path = Path(cfg["path"])
    short = cfg["short_name"]

    df = safe_read_csv(path).copy()

    if "question_id" not in df.columns:
        df["question_id"] = [f"Q{i + 1:04d}" for i in range(len(df))]

    cols = detect_columns(df, short)

    if cols["pred"] is None and cols["correct"] is None:
        raise ValueError(
            f"Cannot detect prediction or correctness column for {cfg['label']} in {path}"
        )

    if cols["gold"] is None and cols["correct"] is None:
        raise ValueError(
            f"Cannot detect gold answer or correctness column for {cfg['label']} in {path}"
        )

    if cols["pred"] is not None:
        pred = df[cols["pred"]].apply(normalize_answer)
    else:
        pred = pd.Series([""] * len(df))

    if cols["gold"] is not None:
        gold = df[cols["gold"]].apply(normalize_answer)
    else:
        gold = pd.Series([""] * len(df))

    if cols["correct"] is not None:
        correct = df[cols["correct"]].apply(normalize_bool)
        if cols["pred"] is not None and cols["gold"] is not None:
            correct = correct.where(correct.notna(), pred == gold)
    else:
        correct = pred == gold

    if cols["valid"] is not None:
        valid = df[cols["valid"]].apply(normalize_bool)
        valid = valid.where(valid.notna(), pred.isin(["A", "B", "C", "D", "E"]))
    else:
        valid = pred.isin(["A", "B", "C", "D", "E"])

    confidence = df[cols["confidence"]] if cols["confidence"] is not None else ""
    reason = df[cols["reason"]] if cols["reason"] is not None else ""
    run_name = df[cols["run_name"]] if cols["run_name"] is not None else path.parent.name

    out = pd.DataFrame(
        {
            "question_id": df["question_id"].astype(str),
            f"{short}_predicted_answer": pred,
            f"{short}_is_correct": correct.astype(bool),
            f"{short}_prediction_valid": valid.astype(bool),
            f"{short}_confidence": confidence,
            f"{short}_reason": reason,
            f"{short}_run_name": run_name,
        }
    )

    optional_cols = [
        "_raw_model_output",
        "_raw_response_text",
        "_finish_reason",
        "_api_usage",
        "top1_score",
        "retrieval_failed",
        "n_evidence_used",
        "retrieval_info",
        "retrieved_evidence",
    ]

    for col in optional_cols:
        if col in df.columns:
            suffix = col if col.startswith("_") else "_" + col
            out[f"{short}{suffix}"] = df[col]

    return out.sort_values("question_id").reset_index(drop=True)


def build_full_and_simple_tables(
    model_configs: List[Dict[str, Any]],
    model_details: Dict[str, pd.DataFrame],
    base_table: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    full = base_table.copy()

    for cfg in model_configs:
        short = cfg["short_name"]
        detail = model_details[short]
        full = full.merge(detail, on="question_id", how="left")

    simple_cols = [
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

    simple = full[simple_cols].copy()

    for cfg in model_configs:
        short = cfg["short_name"]
        simple[f"{short}_predicted_answer"] = full[f"{short}_predicted_answer"]
        simple[f"{short}_is_correct"] = full[f"{short}_is_correct"]

    return (
        full.sort_values("question_id").reset_index(drop=True),
        simple.sort_values("question_id").reset_index(drop=True),
    )


# ============================================================
# Statistical analysis
# ============================================================

def build_model_summary(
    full_df: pd.DataFrame,
    model_configs: List[Dict[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for cfg in model_configs:
        short = cfg["short_name"]
        correct_col = f"{short}_is_correct"
        valid_col = f"{short}_prediction_valid"

        if correct_col not in full_df.columns:
            raise ValueError(f"Missing correctness column: {correct_col}")

        values = full_df[correct_col].dropna().astype(bool)
        n = int(len(values))
        correct = int(values.sum())
        acc = correct / n if n else 0.0
        ci_low, ci_high = wilson_ci(correct, n)

        invalid = ""
        if valid_col in full_df.columns:
            invalid = int((~full_df[valid_col].fillna(False).astype(bool)).sum())

        rows.append(
            {
                "model": cfg["label"],
                "short_name": short,
                "pipeline": cfg["pipeline"],
                "n": n,
                "correct": correct,
                "accuracy": round(acc, 6),
                "accuracy_%": round(acc * 100, 2),
                "95%CI_low": round(ci_low, 6),
                "95%CI_high": round(ci_high, 6),
                "95%CI_%": f"{ci_low * 100:.2f}-{ci_high * 100:.2f}",
                "invalid_prediction_count": invalid,
                "source_file": str(cfg["path"]),
            }
        )

    return pd.DataFrame(rows)


def get_complete_correctness_matrix(
    full_df: pd.DataFrame,
    model_configs: List[Dict[str, Any]],
) -> pd.DataFrame:
    cols = [f"{cfg['short_name']}_is_correct" for cfg in model_configs]
    missing = [c for c in cols if c not in full_df.columns]

    if missing:
        raise ValueError(f"Missing correctness columns: {missing}")

    matrix = full_df[["question_id"] + cols].copy()

    for col in cols:
        matrix[col] = matrix[col].apply(normalize_bool)

    before = len(matrix)
    matrix = matrix.dropna(subset=cols).reset_index(drop=True)
    after = len(matrix)

    if before != after:
        print(f"Warning: {before - after} rows dropped because of missing correctness values.")

    for col in cols:
        matrix[col] = matrix[col].astype(bool)

    return matrix


def cochran_q_test(
    correctness_df: pd.DataFrame,
    model_configs: List[Dict[str, Any]],
    alpha: float,
) -> Dict[str, Any]:
    cols = [f"{cfg['short_name']}_is_correct" for cfg in model_configs]
    X = correctness_df[cols].astype(int)

    n = X.shape[0]
    k = X.shape[1]

    if k < 2:
        raise ValueError("Cochran Q test requires at least two models.")

    col_sums = X.sum(axis=0)
    row_sums = X.sum(axis=1)
    grand_sum = int(col_sums.sum())

    numerator = (k - 1) * (k * float((col_sums ** 2).sum()) - float(grand_sum ** 2))
    denominator = k * float(row_sums.sum()) - float((row_sums ** 2).sum())

    if denominator == 0:
        q_stat = 0.0
        p_value = 1.0
    else:
        q_stat = numerator / denominator
        p_value = float(chi2.sf(q_stat, df=k - 1))

    return {
        "test": "Cochran Q",
        "n_complete_cases": int(n),
        "n_models": int(k),
        "df": int(k - 1),
        "statistic_Q": round(float(q_stat), 6),
        "p_value": p_value,
        "p_value_formatted": format_p_value(p_value),
        "alpha": alpha,
        "significant_at_alpha": bool(p_value < alpha),
        "model_order": "; ".join([cfg["label"] for cfg in model_configs]),
    }


def pairwise_mcnemar_tests(
    correctness_df: pd.DataFrame,
    model_configs: List[Dict[str, Any]],
    alpha: float,
) -> pd.DataFrame:
    n_models = len(model_configs)
    n_comparisons = n_models * (n_models - 1) // 2

    if n_comparisons <= 0:
        return pd.DataFrame()

    adjusted_alpha = alpha / n_comparisons

    rows: List[Dict[str, Any]] = []

    for cfg_a, cfg_b in itertools.combinations(model_configs, 2):
        a_label = cfg_a["label"]
        b_label = cfg_b["label"]
        a_short = cfg_a["short_name"]
        b_short = cfg_b["short_name"]

        a_col = f"{a_short}_is_correct"
        b_col = f"{b_short}_is_correct"

        a_correct = correctness_df[a_col].astype(bool)
        b_correct = correctness_df[b_col].astype(bool)

        both_correct = int((a_correct & b_correct).sum())
        a_only = int((a_correct & ~b_correct).sum())
        b_only = int((~a_correct & b_correct).sum())
        both_wrong = int((~a_correct & ~b_correct).sum())
        discordant = a_only + b_only

        if discordant == 0:
            p_unadjusted = 1.0
        else:
            p_unadjusted = float(
                binomtest(
                    k=min(a_only, b_only),
                    n=discordant,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )

        p_adjusted = min(p_unadjusted * n_comparisons, 1.0)

        direction = "tie"
        if a_only > b_only:
            direction = f"{a_label} higher"
        elif b_only > a_only:
            direction = f"{b_label} higher"

        rows.append(
            {
                "model_1": a_label,
                "model_2": b_label,
                "n_complete_cases": int(len(correctness_df)),
                "both_correct": both_correct,
                "model_1_correct_model_2_wrong_b": a_only,
                "model_1_wrong_model_2_correct_c": b_only,
                "both_wrong": both_wrong,
                "discordant_pairs_b_plus_c": discordant,
                "unadjusted_p": p_unadjusted,
                "unadjusted_p_formatted": format_p_value(p_unadjusted),
                "bonferroni_adjusted_p": p_adjusted,
                "bonferroni_adjusted_p_formatted": format_p_value(p_adjusted),
                "n_pairwise_comparisons": n_comparisons,
                "bonferroni_alpha_prime_for_unadjusted_p": adjusted_alpha,
                "significant_by_adjusted_p_lt_alpha": bool(p_adjusted < alpha),
                "significant_by_unadjusted_p_lt_alpha_prime": bool(p_unadjusted < adjusted_alpha),
                "direction": direction,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Reports and workbook
# ============================================================

def build_markdown_report(
    output_dir: Path,
    model_configs: List[Dict[str, Any]],
    model_summary: pd.DataFrame,
    cochran_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    full_df: pd.DataFrame,
    simple_df: pd.DataFrame,
    alpha: float,
) -> None:
    n_models = len(model_configs)
    n_comparisons = n_models * (n_models - 1) // 2
    adjusted_alpha = alpha / n_comparisons if n_comparisons else ""

    lines: List[str] = []

    lines.append("# MCQ statistical analysis report")
    lines.append("")
    lines.append(f"Generated at: {now_iso()}")
    lines.append("")

    lines.append("## Model-level accuracy")
    lines.append("")
    lines.append(
        df_to_markdown(
            model_summary[
                [
                    "model",
                    "n",
                    "correct",
                    "accuracy_%",
                    "95%CI_%",
                    "invalid_prediction_count",
                ]
            ]
        )
    )
    lines.append("")

    lines.append("## Cochran Q test")
    lines.append("")
    lines.append(df_to_markdown(cochran_df))
    lines.append("")

    lines.append("## Pairwise exact McNemar tests")
    lines.append("")
    lines.append(
        f"Number of pairwise comparisons: {n_comparisons}. "
        f"Bonferroni alpha prime for unadjusted p-values: {adjusted_alpha}."
    )
    lines.append("")
    lines.append(df_to_markdown(mcnemar_df))
    lines.append("")

    lines.append("## Question-level detail tables")
    lines.append("")
    lines.append(f"- Full detail table: `02_question_details_full.csv` ({len(full_df)} rows)")
    lines.append(f"- Simple detail table: `03_question_details_simple.csv` ({len(simple_df)} rows)")
    lines.append("")

    (output_dir / "06_mcq_statistics_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def save_excel_workbook(
    output_dir: Path,
    model_summary: pd.DataFrame,
    cochran_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    simple_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> None:
    xlsx_path = output_dir / "00_mcq_statistics.xlsx"

    full_excel = full_df.copy()

    for col in full_excel.columns:
        full_excel[col] = full_excel[col].apply(truncate_for_excel)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        model_summary.to_excel(writer, sheet_name="Model summary", index=False)
        cochran_df.to_excel(writer, sheet_name="Cochran Q", index=False)
        mcnemar_df.to_excel(writer, sheet_name="Pairwise McNemar", index=False)
        simple_df.to_excel(writer, sheet_name="Simple details", index=False)
        full_excel.to_excel(writer, sheet_name="Full details", index=False)


def save_outputs(
    output_dir: Path,
    model_configs: List[Dict[str, Any]],
    model_summary: pd.DataFrame,
    cochran_df: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    full_df: pd.DataFrame,
    simple_df: pd.DataFrame,
    correctness_df: pd.DataFrame,
    alpha: float,
) -> None:
    ensure_dir(output_dir)

    save_table(model_summary, output_dir, "01_model_summary")

    full_df.to_csv(
        output_dir / "02_question_details_full.csv",
        index=False,
        encoding="utf-8-sig",
    )

    simple_df.to_csv(
        output_dir / "03_question_details_simple.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_table(cochran_df, output_dir, "04_cochrans_q")
    save_table(mcnemar_df, output_dir, "05_pairwise_mcnemar")

    correctness_df.to_csv(
        output_dir / "07_correctness_matrix.csv",
        index=False,
        encoding="utf-8-sig",
    )

    build_markdown_report(
        output_dir=output_dir,
        model_configs=model_configs,
        model_summary=model_summary,
        cochran_df=cochran_df,
        mcnemar_df=mcnemar_df,
        full_df=full_df,
        simple_df=simple_df,
        alpha=alpha,
    )

    save_excel_workbook(
        output_dir=output_dir,
        model_summary=model_summary,
        cochran_df=cochran_df,
        mcnemar_df=mcnemar_df,
        simple_df=simple_df,
        full_df=full_df,
    )

    n_models = len(model_configs)
    n_comparisons = n_models * (n_models - 1) // 2

    manifest = {
        "generated_at": now_iso(),
        "script": "src/08_analyze_mcq_statistics.py",
        "alpha": alpha,
        "n_models": n_models,
        "n_pairwise_comparisons": n_comparisons,
        "bonferroni_alpha_prime_for_unadjusted_p": alpha / n_comparisons
        if n_comparisons else None,
        "models": [
            {
                "label": cfg["label"],
                "short_name": cfg["short_name"],
                "path": str(cfg["path"]),
                "pipeline": cfg["pipeline"],
            }
            for cfg in model_configs
        ],
        "outputs": [
            "00_mcq_statistics.xlsx",
            "01_model_summary.csv",
            "01_model_summary.md",
            "02_question_details_full.csv",
            "03_question_details_simple.csv",
            "04_cochrans_q.csv",
            "04_cochrans_q.md",
            "05_pairwise_mcnemar.csv",
            "05_pairwise_mcnemar.md",
            "06_mcq_statistics_report.md",
            "07_correctness_matrix.csv",
            "analysis_manifest.json",
        ],
    }

    write_json(output_dir / "analysis_manifest.json", manifest)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze MCQ statistics across multiple models."
    )

    parser.add_argument(
        "--model_config_path",
        type=str,
        default=None,
        help="Optional JSON file containing model configs.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory.",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Statistical significance level.",
    )

    args = parser.parse_args()

    model_config_path = Path(args.model_config_path) if args.model_config_path else None
    output_dir = Path(args.output_dir)
    alpha = float(args.alpha)

    model_configs = load_model_configs(model_config_path)

    if len(model_configs) < 2:
        raise ValueError("At least two model prediction files are required.")

    ensure_dir(output_dir)

    print("=" * 100)
    print("MCQ statistical analysis")
    print("=" * 100)
    print("Output dir:", output_dir)
    print("Alpha:", alpha)
    print("Models:")

    for cfg in model_configs:
        print(f"  - {cfg['label']}")
        print(f"    path: {cfg['path']}")

    print("=" * 100)

    reference_df = safe_read_csv(Path(model_configs[0]["path"]))
    base_table = build_base_question_table(reference_df)

    model_details: Dict[str, pd.DataFrame] = {}

    for cfg in model_configs:
        print(f"Loading: {cfg['label']}")
        model_details[cfg["short_name"]] = extract_one_model_details(cfg)

    full_df, simple_df = build_full_and_simple_tables(
        model_configs=model_configs,
        model_details=model_details,
        base_table=base_table,
    )

    model_summary = build_model_summary(
        full_df=full_df,
        model_configs=model_configs,
    )

    correctness_df = get_complete_correctness_matrix(
        full_df=full_df,
        model_configs=model_configs,
    )

    cochran_result = cochran_q_test(
        correctness_df=correctness_df,
        model_configs=model_configs,
        alpha=alpha,
    )

    cochran_df = pd.DataFrame([cochran_result])

    mcnemar_df = pairwise_mcnemar_tests(
        correctness_df=correctness_df,
        model_configs=model_configs,
        alpha=alpha,
    )

    save_outputs(
        output_dir=output_dir,
        model_configs=model_configs,
        model_summary=model_summary,
        cochran_df=cochran_df,
        mcnemar_df=mcnemar_df,
        full_df=full_df,
        simple_df=simple_df,
        correctness_df=correctness_df,
        alpha=alpha,
    )

    print("\nModel summary:")
    print(
        model_summary[
            [
                "model",
                "n",
                "correct",
                "accuracy_%",
                "95%CI_%",
            ]
        ].to_string(index=False)
    )

    print("\nCochran Q:")
    print(cochran_df.to_string(index=False))

    print("\nPairwise McNemar:")
    if not mcnemar_df.empty:
        print(
            mcnemar_df[
                [
                    "model_1",
                    "model_2",
                    "model_1_correct_model_2_wrong_b",
                    "model_1_wrong_model_2_correct_c",
                    "unadjusted_p_formatted",
                    "bonferroni_adjusted_p_formatted",
                    "bonferroni_alpha_prime_for_unadjusted_p",
                    "significant_by_adjusted_p_lt_alpha",
                    "direction",
                ]
            ].to_string(index=False)
        )

    print("\nSaved outputs:")
    print(f"  {output_dir / '00_mcq_statistics.xlsx'}")
    print(f"  {output_dir / '01_model_summary.csv'}")
    print(f"  {output_dir / '02_question_details_full.csv'}")
    print(f"  {output_dir / '03_question_details_simple.csv'}")
    print(f"  {output_dir / '04_cochrans_q.csv'}")
    print(f"  {output_dir / '05_pairwise_mcnemar.csv'}")
    print(f"  {output_dir / '06_mcq_statistics_report.md'}")
    print(f"  {output_dir / '07_correctness_matrix.csv'}")
    print("=" * 100)
    print("[DONE] MCQ statistics completed.")
    print("=" * 100)


if __name__ == "__main__":
    main()