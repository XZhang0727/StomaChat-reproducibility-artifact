# -*- coding: utf-8 -*-
"""
05_run_sensitivity_analysis.py

Run sensitivity analyses for top-k, similarity threshold, and temperature.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ============================================================
# Core experiment settings
# ============================================================

EVAL_SCRIPT = "src/04_run_mcq_evaluation.py"

DEFAULT_INPUT_PATH = "data_examples/sample_mcq_questions.jsonl"
DEFAULT_EVAL_DIR = "outputs_example/eval"
DEFAULT_OUTPUT_DIR = "outputs_example/sensitivity_analysis"

DEFAULT_RETRIEVAL_MODE = "section"
DEFAULT_TOP_K = 10
DEFAULT_CANDIDATE_TOP_K = 10
DEFAULT_THRESHOLD = None
DEFAULT_TEMPERATURE = 0.0

TOPK_VALUES = [1, 3, 5, 10]
THRESHOLD_VALUES = [None, 0.5, 0.6, 0.7]
TEMPERATURE_VALUES = [0.0, 0.3, 0.9]
TEMPERATURE_REPS = 3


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


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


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


def append_log(output_dir: Path, text: str) -> None:
    ensure_dir(output_dir)

    with (output_dir / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(text.rstrip("\n") + "\n")


def log(output_dir: Path, text: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    append_log(output_dir, f"[{ts}] {text}")


def count_input_questions(input_path: Path) -> int:
    return len(read_jsonl(input_path))


def prediction_count(run_dir: Path) -> int:
    pred_path = run_dir / "predictions.csv"

    if not pred_path.exists():
        return 0

    try:
        return len(pd.read_csv(pred_path))
    except Exception:
        return 0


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
# Formatting
# ============================================================

def value_to_label(value: Any) -> str:
    if value is None:
        return "none"

    text = str(value).strip()
    text = text.replace(".", "p")
    text = text.replace("-", "m")

    return text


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


# ============================================================
# Run naming
# ============================================================

def make_topk_run_name(top_k: int) -> str:
    return f"sens_topk_{top_k}"


def make_threshold_run_name(threshold: Optional[float]) -> str:
    return f"sens_threshold_{value_to_label(threshold)}"


def make_temperature_run_name(temperature: float, rep: int) -> str:
    return f"sens_temperature_{value_to_label(temperature)}_rep{rep}"


def build_run_plan(analysis: str) -> List[Dict[str, Any]]:
    plans: List[Dict[str, Any]] = []

    if analysis in {"topk", "all"}:
        for top_k in TOPK_VALUES:
            plans.append(
                {
                    "analysis": "topk",
                    "run_name": make_topk_run_name(top_k),
                    "top_k": top_k,
                    "candidate_top_k": max(top_k, DEFAULT_CANDIDATE_TOP_K),
                    "threshold": None,
                    "temperature": DEFAULT_TEMPERATURE,
                    "rep": None,
                }
            )

    if analysis in {"threshold", "all"}:
        for threshold in THRESHOLD_VALUES:
            plans.append(
                {
                    "analysis": "threshold",
                    "run_name": make_threshold_run_name(threshold),
                    "top_k": DEFAULT_TOP_K,
                    "candidate_top_k": DEFAULT_CANDIDATE_TOP_K,
                    "threshold": threshold,
                    "temperature": DEFAULT_TEMPERATURE,
                    "rep": None,
                }
            )

    if analysis in {"temperature", "all"}:
        for temperature in TEMPERATURE_VALUES:
            for rep in range(1, TEMPERATURE_REPS + 1):
                plans.append(
                    {
                        "analysis": "temperature",
                        "run_name": make_temperature_run_name(temperature, rep),
                        "top_k": DEFAULT_TOP_K,
                        "candidate_top_k": DEFAULT_CANDIDATE_TOP_K,
                        "threshold": None,
                        "temperature": temperature,
                        "rep": rep,
                    }
                )

    return plans


# ============================================================
# Retrieval log summary
# ============================================================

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
    n_evidence_used: List[float] = []
    section_counts: List[float] = []
    section_chars: List[float] = []
    failed_count = 0
    valid_info_count = 0

    for row in rows:
        info = row.get("retrieval_info", row)

        if not isinstance(info, dict):
            continue

        valid_info_count += 1

        if info.get("retrieval_failed", False):
            failed_count += 1

        if info.get("top1_score") is not None:
            try:
                top1_scores.append(float(info.get("top1_score")))
            except Exception:
                pass

        if info.get("n_evidence_used") is not None:
            try:
                n_evidence_used.append(float(info.get("n_evidence_used")))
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
    if valid_info_count > 0:
        failed_rate = round(failed_count / valid_info_count, 6)

    return {
        "retrieval_failed_count": failed_count,
        "retrieval_failed_rate": failed_rate,
        "mean_top1_score": mean(top1_scores),
        "median_top1_score": median(top1_scores),
        "mean_n_evidence_used": mean(n_evidence_used),
        "mean_section_expanded_node_count": mean(section_counts),
        "mean_section_context_chars": round(sum(section_chars) / len(section_chars), 1)
        if section_chars else "",
    }


# ============================================================
# Summary extraction
# ============================================================

def load_summary_for_run(eval_dir: Path, plan: Dict[str, Any]) -> Dict[str, Any]:
    run_name = str(plan["run_name"])
    run_dir = eval_dir / run_name

    summary = read_json(run_dir / "summary.json")
    config = read_json(run_dir / "config.json")
    retrieval = extract_retrieval_stats(run_dir)

    pred_path = run_dir / "predictions.csv"

    n = summary.get("n")
    correct = summary.get("correct")
    accuracy = summary.get("accuracy")

    if pred_path.exists() and (n is None or correct is None or accuracy is None):
        try:
            df = pd.read_csv(pred_path)
            n = len(df)

            if "is_correct" in df.columns:
                correct = int(df["is_correct"].astype(bool).sum())
            elif "correct" in df.columns:
                correct = int(df["correct"].astype(bool).sum())
            else:
                correct = ""

            if isinstance(correct, int) and n:
                accuracy = correct / n
        except Exception:
            pass

    status = "complete" if n not in [None, ""] else "missing"

    if status == "missing":
        return {
            "analysis": plan.get("analysis"),
            "run_name": run_name,
            "status": "missing",
            "top_k": plan.get("top_k"),
            "candidate_top_k": plan.get("candidate_top_k"),
            "threshold": "None" if plan.get("threshold") is None else plan.get("threshold"),
            "temperature": plan.get("temperature"),
            "rep": plan.get("rep"),
            "n": "",
            "correct": "",
            "accuracy": "",
            "accuracy_%": "",
            "95%CI_%": "",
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
        "analysis": plan.get("analysis"),
        "run_name": run_name,
        "status": "complete",
        "top_k": config.get("top_k", plan.get("top_k")),
        "candidate_top_k": config.get("candidate_top_k", plan.get("candidate_top_k")),
        "threshold": "None" if config.get("threshold", plan.get("threshold")) is None else config.get("threshold", plan.get("threshold")),
        "temperature": config.get("temperature", plan.get("temperature")),
        "rep": plan.get("rep"),
        "n": n,
        "correct": correct,
        "accuracy": round(float(accuracy), 6) if accuracy not in [None, ""] else "",
        "accuracy_%": percent(accuracy) if accuracy not in [None, ""] else "",
        "95%CI_%": ci_text,
        **retrieval,
    }


def build_summary_table(eval_dir: Path, plans: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = [
        load_summary_for_run(eval_dir, plan)
        for plan in plans
    ]

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    sort_cols = []
    for col in ["analysis", "top_k", "threshold", "temperature", "rep"]:
        if col in df.columns:
            sort_cols.append(col)

    if sort_cols:
        df = df.sort_values(sort_cols, kind="stable")

    return df.reset_index(drop=True)

# ============================================================
# Report and manifest
# ============================================================

def write_analysis_report(
    summary_df: pd.DataFrame,
    output_dir: Path,
    analysis: str,
) -> None:
    ensure_dir(output_dir)

    lines: List[str] = []
    lines.append(f"# {analysis} sensitivity analysis")
    lines.append("")
    lines.append(f"Generated at: {now_iso()}")
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(df_to_markdown(summary_df))
    lines.append("")

    complete = summary_df[summary_df["status"] == "complete"].copy()

    if not complete.empty and "accuracy" in complete.columns:
        complete["_acc_float"] = complete["accuracy"].apply(
            lambda x: float(x) if x not in ["", None] else -1
        )

        best = complete.sort_values(
            ["_acc_float", "correct"],
            ascending=False,
        ).iloc[0]

        lines.append("## Best-performing setting")
        lines.append("")

        if analysis == "topk":
            lines.append(
                f"- Best top_k: {best.get('top_k')}"
            )
        elif analysis == "threshold":
            lines.append(
                f"- Best threshold: {best.get('threshold')}"
            )
        elif analysis == "temperature":
            lines.append(
                f"- Best temperature-run: temperature={best.get('temperature')}, "
                f"rep={best.get('rep')}"
            )
        else:
            lines.append(
                f"- Best run: {best.get('run_name')}"
            )

        lines.append(f"- Accuracy: {best.get('accuracy_%')}%")
        lines.append(f"- Correct / n: {best.get('correct')}/{best.get('n')}")
        lines.append(f"- 95% CI: {best.get('95%CI_%')}")
        lines.append("")

    if analysis == "temperature":
        temp_summary = build_temperature_stability_summary(summary_df)

        if not temp_summary.empty:
            lines.append("## Temperature-level stability summary")
            lines.append("")
            lines.append(df_to_markdown(temp_summary))
            lines.append("")

            save_table(
                temp_summary,
                output_dir,
                "temperature_stability_group_summary",
            )

    report_path = output_dir / f"{analysis}_sensitivity_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_temperature_stability_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()

    if "temperature" not in summary_df.columns:
        return pd.DataFrame()

    complete = summary_df[summary_df["status"] == "complete"].copy()

    if complete.empty:
        return pd.DataFrame()

    complete["accuracy_numeric"] = pd.to_numeric(
        complete["accuracy"],
        errors="coerce",
    )

    rows: List[Dict[str, Any]] = []

    for temperature, group in complete.groupby("temperature", dropna=False):
        acc = group["accuracy_numeric"].dropna()

        if len(acc) == 0:
            continue

        rows.append(
            {
                "temperature": temperature,
                "n_runs": int(len(acc)),
                "mean_accuracy": round(float(acc.mean()), 6),
                "sd_accuracy": round(float(acc.std(ddof=1)), 6) if len(acc) > 1 else 0.0,
                "min_accuracy": round(float(acc.min()), 6),
                "max_accuracy": round(float(acc.max()), 6),
                "mean_accuracy_%": f"{float(acc.mean()) * 100:.2f}",
                "sd_accuracy_%": f"{float(acc.std(ddof=1)) * 100:.2f}" if len(acc) > 1 else "0.00",
                "min_accuracy_%": f"{float(acc.min()) * 100:.2f}",
                "max_accuracy_%": f"{float(acc.max()) * 100:.2f}",
            }
        )

    return pd.DataFrame(rows)


def save_current_summary(
    eval_dir: Path,
    output_dir: Path,
    analysis: str,
    plans: List[Dict[str, Any]],
    args: argparse.Namespace,
    run_statuses: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    summary_df = build_summary_table(eval_dir, plans)

    save_table(
        summary_df,
        output_dir,
        f"{analysis}_sensitivity_summary",
    )

    write_analysis_report(
        summary_df=summary_df,
        output_dir=output_dir,
        analysis=analysis,
    )

    manifest = {
        "generated_at": now_iso(),
        "analysis": analysis,
        "eval_script": EVAL_SCRIPT,
        "input_path": args.input_path,
        "eval_dir": str(eval_dir),
        "output_dir": str(output_dir),
        "fixed_parameters": {
            "retrieval_mode": args.retrieval_mode,
            "candidate_top_k": args.candidate_top_k,
            "default_top_k": args.top_k,
            "default_threshold": args.threshold,
            "default_temperature": args.temperature,
        },
        "plans": plans,
        "run_statuses": run_statuses or [],
        "summary": summary_df.to_dict(orient="records"),
    }

    write_json(output_dir / f"{analysis}_analysis_manifest.json", manifest)

    return summary_df


# ============================================================
# Subprocess runner
# ============================================================

def build_eval_command(
    args: argparse.Namespace,
    plan: Dict[str, Any],
    force: bool,
) -> List[str]:
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--mode",
        "rag",
        "--retrieval_mode",
        str(args.retrieval_mode),
        "--input_path",
        str(args.input_path),
        "--output_dir",
        str(args.eval_dir),
        "--run_name",
        str(plan["run_name"]),
        "--top_k",
        str(plan["top_k"]),
        "--candidate_top_k",
        str(plan["candidate_top_k"]),
        "--temperature",
        str(plan["temperature"]),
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
        "--max_retries",
        str(args.max_retries),
        "--timeout_seconds",
        str(args.timeout_seconds),
    ]

    if plan.get("threshold") is not None:
        cmd.extend(["--threshold", str(plan["threshold"])])

    if args.no_dedup_by_parent:
        cmd.append("--no_dedup_by_parent")

    if args.no_parent_heading:
        cmd.append("--no_parent_heading")

    if args.retrieval_mode == "rerank_section":
        cmd.extend(
            [
                "--reranker_model_name",
                str(args.reranker_model_name),
                "--reranker_device",
                str(args.reranker_device),
                "--reranker_batch_size",
                str(args.reranker_batch_size),
                "--reranker_max_length",
                str(args.reranker_max_length),
                "--reranker_max_candidate_chars",
                str(args.reranker_max_candidate_chars),
            ]
        )

        if args.no_reranker_normalize:
            cmd.append("--no_reranker_normalize")

    if args.use_fp16:
        cmd.append("--use_fp16")

    if args.show_retrieval_progress:
        cmd.append("--show_retrieval_progress")

    if args.max_questions is not None:
        cmd.extend(["--max_questions", str(args.max_questions)])

    if args.save_prompts:
        cmd.append("--save_prompts")

    if force:
        cmd.append("--force")

    return cmd


def run_one_experiment_once(
    args: argparse.Namespace,
    plan: Dict[str, Any],
    output_dir: Path,
    force: bool,
) -> int:
    cmd = build_eval_command(
        args=args,
        plan=plan,
        force=force,
    )

    msg = "\n" + "=" * 100 + "\n"
    msg += f"[RUN] {plan['analysis']} | run_name={plan['run_name']}\n"
    msg += " ".join(cmd) + "\n"
    msg += "=" * 100

    print(msg)
    append_log(output_dir, msg)

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None

    for line in process.stdout:
        print(line, end="")
        append_log(output_dir, line.rstrip("\n"))

    process.wait()

    if process.returncode != 0:
        msg = f"[ERROR] {plan['run_name']} failed with returncode={process.returncode}"
        print(msg)
        log(output_dir, msg)
        return int(process.returncode)

    msg = f"[DONE] {plan['run_name']} finished."
    print(msg)
    log(output_dir, msg)

    return 0


def run_one_experiment_with_retry(
    args: argparse.Namespace,
    plan: Dict[str, Any],
    eval_dir: Path,
    output_dir: Path,
    expected_n: int,
) -> str:
    run_name = str(plan["run_name"])
    run_dir = eval_dir / run_name

    if not args.force and args.max_questions is None and run_is_complete(run_dir, expected_n):
        msg = f"[SKIP] {run_name} already complete."
        print(msg)
        log(output_dir, msg)
        return "skipped"

    for attempt in range(1, args.runner_max_retries + 1):
        current_n = prediction_count(run_dir)

        msg = (
            f"[STATUS] {run_name} attempt={attempt}/{args.runner_max_retries}, "
            f"current_predictions={current_n}/{expected_n}"
        )
        print(msg)
        log(output_dir, msg)

        force_this_attempt = args.force and attempt == 1

        code = run_one_experiment_once(
            args=args,
            plan=plan,
            output_dir=output_dir,
            force=force_this_attempt,
        )

        current_n_after = prediction_count(run_dir)

        if run_is_complete(run_dir, expected_n):
            msg = f"[DONE] {run_name} complete: {current_n_after}/{expected_n}"
            print(msg)
            log(output_dir, msg)
            return "completed"

        if code == 0:
            msg = (
                f"[WARN] {run_name} returned 0 but is incomplete: "
                f"{current_n_after}/{expected_n}"
            )
        else:
            msg = (
                f"[WARN] {run_name} exited with returncode={code}; "
                f"current_predictions={current_n_after}/{expected_n}"
            )

        print(msg)
        log(output_dir, msg)

        if attempt < args.runner_max_retries:
            retry_msg = f"[RETRY] Waiting {args.retry_wait_seconds}s before retrying {run_name}."
            print(retry_msg)
            log(output_dir, retry_msg)
            time.sleep(args.retry_wait_seconds)

    fail_msg = f"[FAILED] {run_name} did not complete after retries."
    print(fail_msg)
    log(output_dir, fail_msg)

    return "failed"

# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run top-k, threshold, and temperature sensitivity analyses."
    )

    parser.add_argument(
        "--analysis",
        type=str,
        default="all",
        choices=["topk", "threshold", "temperature", "all"],
        help="Sensitivity analysis to run.",
    )

    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Input MCQ JSONL file.",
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
        help="Sensitivity analysis output directory.",
    )

    parser.add_argument(
        "--retrieval_mode",
        type=str,
        default=DEFAULT_RETRIEVAL_MODE,
        choices=["plain", "section", "rerank_section"],
        help="RAG retrieval mode used by 04_run_mcq_evaluation.py.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Default top-k setting.",
    )

    parser.add_argument(
        "--candidate_top_k",
        type=int,
        default=DEFAULT_CANDIDATE_TOP_K,
        help="Default candidate top-k setting.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Default threshold setting.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Default temperature setting.",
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
        help="Embedding model for query encoding.",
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
        "--no_dedup_by_parent",
        action="store_true",
        help="Disable section deduplication by parent_id.",
    )

    parser.add_argument(
        "--no_parent_heading",
        action="store_true",
        help="Do not include parent heading in expanded section packages.",
    )

    parser.add_argument(
        "--failed_retrieval_policy",
        type=str,
        default="top1_fallback",
        choices=["top1_fallback", "no_evidence"],
        help="Policy used when no retrieved node passes the threshold.",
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
        help="Maximum token length for reranker.",
    )

    parser.add_argument(
        "--reranker_max_candidate_chars",
        type=int,
        default=1000,
        help="Maximum characters per reranker candidate passage.",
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
        help="Show internal retrieval progress.",
    )

    parser.add_argument(
        "--max_questions",
        type=int,
        default=None,
        help="Evaluate only the first N pending questions.",
    )

    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Maximum API retries per question inside the evaluation script.",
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
        help="Save full prompts in prediction files.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove existing output files for each planned run before evaluation.",
    )

    parser.add_argument(
        "--runner_max_retries",
        type=int,
        default=5,
        help="Maximum subprocess retries per planned run.",
    )

    parser.add_argument(
        "--retry_wait_seconds",
        type=int,
        default=20,
        help="Waiting time before retrying a failed or incomplete run.",
    )

    args = parser.parse_args()

    input_path = Path(args.input_path)
    eval_dir = Path(args.eval_dir)
    base_output_dir = Path(args.output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    expected_n = (
        int(args.max_questions)
        if args.max_questions is not None
        else count_input_questions(input_path)
    )

    if expected_n <= 0:
        raise ValueError(f"No questions found in input file: {input_path}")

    analyses: List[str]
    if args.analysis == "all":
        analyses = ["topk", "threshold", "temperature"]
    else:
        analyses = [args.analysis]

    print("=" * 100)
    print("Sensitivity analysis")
    print("=" * 100)
    print(f"Input path: {input_path}")
    print(f"Eval dir: {eval_dir}")
    print(f"Output dir: {base_output_dir}")
    print(f"Retrieval mode: {args.retrieval_mode}")
    print(f"Expected questions per run: {expected_n}")
    print(f"Analyses: {', '.join(analyses)}")
    print("=" * 100)

    all_statuses: List[Dict[str, Any]] = []

    try:
        for analysis in analyses:
            plans = build_run_plan(analysis)
            output_dir = base_output_dir / analysis
            ensure_dir(output_dir)

            log(output_dir, "=" * 100)
            log(output_dir, f"{analysis} sensitivity analysis started")
            log(output_dir, f"expected_n={expected_n}")
            log(output_dir, "=" * 100)

            save_current_summary(
                eval_dir=eval_dir,
                output_dir=output_dir,
                analysis=analysis,
                plans=plans,
                args=args,
                run_statuses=[],
            )

            run_statuses: List[Dict[str, Any]] = []

            for plan in plans:
                status = run_one_experiment_with_retry(
                    args=args,
                    plan=plan,
                    eval_dir=eval_dir,
                    output_dir=output_dir,
                    expected_n=expected_n,
                )

                status_record = {
                    "analysis": analysis,
                    "run_name": plan["run_name"],
                    "status": status,
                    "top_k": plan.get("top_k"),
                    "candidate_top_k": plan.get("candidate_top_k"),
                    "threshold": plan.get("threshold"),
                    "temperature": plan.get("temperature"),
                    "rep": plan.get("rep"),
                    "predictions_count": prediction_count(eval_dir / str(plan["run_name"])),
                    "time": now_iso(),
                }

                run_statuses.append(status_record)
                all_statuses.append(status_record)

                save_current_summary(
                    eval_dir=eval_dir,
                    output_dir=output_dir,
                    analysis=analysis,
                    plans=plans,
                    args=args,
                    run_statuses=run_statuses,
                )

                if status == "failed":
                    raise RuntimeError(
                        f"Run failed after retries: {plan['run_name']}"
                    )

            final_manifest = read_json(output_dir / f"{analysis}_analysis_manifest.json")
            final_manifest["finished_at"] = now_iso()
            final_manifest["run_statuses"] = run_statuses
            write_json(output_dir / f"{analysis}_analysis_manifest.json", final_manifest)

            log(output_dir, f"{analysis} sensitivity analysis finished")

    except KeyboardInterrupt:
        print("\nInterrupted. Existing outputs are kept.")

        interrupt_manifest = {
            "interrupted_at": now_iso(),
            "analysis": args.analysis,
            "input_path": str(input_path),
            "eval_dir": str(eval_dir),
            "output_dir": str(base_output_dir),
            "statuses": all_statuses,
        }

        write_json(base_output_dir / "interrupted_manifest.json", interrupt_manifest)

        sys.exit(130)

    write_json(
        base_output_dir / "combined_sensitivity_manifest.json",
        {
            "generated_at": now_iso(),
            "analysis": args.analysis,
            "input_path": str(input_path),
            "eval_dir": str(eval_dir),
            "output_dir": str(base_output_dir),
            "expected_n": expected_n,
            "retrieval_mode": args.retrieval_mode,
            "statuses": all_statuses,
        },
    )

    print("\nSensitivity analysis completed.")
    print(f"Output directory: {base_output_dir}")
    print("Generated files include:")
    print("  - *_sensitivity_summary.csv")
    print("  - *_sensitivity_summary.md")
    print("  - *_sensitivity_report.md")
    print("  - *_analysis_manifest.json")
    print("  - run_log.txt")


if __name__ == "__main__":
    main()