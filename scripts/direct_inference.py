"""
Direct inference evaluation for nograph experiment CSVs (03/04/05/06).

Pipeline:
1) Load result CSV (symbol, date, result, ...).
2) Re-assign ground_truth from ts pickle (csi100_ts.pkl / ndx100_ts.pkl).
3) Extract return-bin labels (D5+, U5+, ...) from result text.
4) Aggregate multiple extracted labels into one predicted category.
5) Report Accuracy / Precision / Recall / F1 / MCC (classify_tta_original.py style).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

LABELS = ["D5+", "D5", "D4", "D3", "D2", "D1", "U1", "U2", "U3", "U4", "U5", "U5+"]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
ID2LABEL = {i: x for i, x in enumerate(LABELS)}
DEFAULT_FALLBACK_LABEL = "D1"
DEFAULT_TAIL_CHARS = 600
LABEL_ALT = "|".join(re.escape(x) for x in LABELS)
LABEL_IN_DELIM_RE = re.compile(
    rf"(?:\$\$|\$)\s*({LABEL_ALT})\s*(?:\$\$|\$)",
    re.IGNORECASE,
)
LABEL_IN_QUOTES_RE = re.compile(
    rf'(?:"{{1,2}})\s*({LABEL_ALT})\s*(?:"{{1,2}})',
    re.IGNORECASE,
)
LABEL_IN_SINGLE_QUOTES_RE = re.compile(
    rf"(?:'{{1,2}})\s*({LABEL_ALT})\s*(?:'{{1,2}})",
    re.IGNORECASE,
)
PREDICTION_CONTEXT_RE = re.compile(
    rf"(?:stock\s+return|forecast(?:ed)?|predict(?:ed|ion)?)"
    rf"(?:\s+for\s+[\w.]+\s*)?"
    rf"(?:would\s+be|is|to\s+be|likely\s+to\s+be|between)"
    rf"\s*(?:the\s+)?"
    rf'(?:"{{0,2}})\s*({LABEL_ALT})\s*(?:"{{0,2}})?',
    re.IGNORECASE,
)
LABEL_BARE_RE = re.compile(
    rf"(?<![A-Z0-9+])({LABEL_ALT})(?![A-Z0-9+])",
    re.IGNORECASE,
)

DEFAULT_SUITE_DIR = None
DEFAULT_TS_DIR = None


def _default_suite_dir() -> Path:
    from paths_config import output_dir
    return output_dir()


def _default_ts_dir() -> Path:
    from paths_config import data_dir
    return data_dir()


def normalize_date(value) -> str:
    return pd.to_datetime(value).strftime("%Y-%m-%d")


def normalize_symbol(value, market: str | None) -> str:
    symbol = str(value).strip()
    if market == "csi100" and symbol.isdigit():
        return symbol.zfill(6)
    return symbol


def infer_market(path: Path) -> str | None:
    name = path.name.lower()
    if "csi100" in name:
        return "csi100"
    if "ndx100" in name:
        return "ndx100"
    return None


def default_ts_path(path: Path, ts_dir: Path) -> Path:
    market = infer_market(path)
    if market is None:
        raise ValueError(f"Cannot infer market from filename: {path.name}")
    return ts_dir / f"{market}_ts.pkl"


def canonical_label(raw: str) -> str | None:
    raw_norm = raw.strip().upper()
    for label in LABELS:
        if raw_norm == label.upper():
            return label
    return None


def _search_labels(text: str, pattern: re.Pattern[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(text):
        label = canonical_label(match.group(1))
        if label and label not in seen:
            found.append(label)
            seen.add(label)
    return found


def _merge_label_lists(*groups: list[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for label in group:
            if label not in seen:
                found.append(label)
                seen.add(label)
    return found


def extract_labels_from_result(
    result_text: str,
    header_chars: int = 400,
    tail_chars: int = DEFAULT_TAIL_CHARS,
) -> list[str]:
    """
    Extract return-bin labels from model output with multiple fallbacks.

    Priority (high -> low):
      1) $LABEL$ / $$LABEL$$ in head/tail
      2) "LABEL" / ""LABEL"" / 'LABEL' in head/tail
      3) prediction-sentence context (e.g. would be "U2")
      4) bare LABEL token in tail, then full text
    """
    if not isinstance(result_text, str) or not result_text.strip():
        return []

    head = result_text[:header_chars]
    tail = result_text[-tail_chars:] if len(result_text) > tail_chars else result_text

    dollar_labels = _merge_label_lists(
        _search_labels(head, LABEL_IN_DELIM_RE),
        _search_labels(tail, LABEL_IN_DELIM_RE),
    )
    if dollar_labels:
        return dollar_labels

    quote_labels = _merge_label_lists(
        _search_labels(head, LABEL_IN_QUOTES_RE),
        _search_labels(tail, LABEL_IN_QUOTES_RE),
        _search_labels(head, LABEL_IN_SINGLE_QUOTES_RE),
        _search_labels(tail, LABEL_IN_SINGLE_QUOTES_RE),
    )
    if quote_labels:
        return quote_labels

    context_labels = _merge_label_lists(
        _search_labels(head, PREDICTION_CONTEXT_RE),
        _search_labels(tail, PREDICTION_CONTEXT_RE),
    )
    if context_labels:
        return context_labels

    tail_bare_labels = _search_labels(tail, LABEL_BARE_RE)
    if tail_bare_labels:
        return tail_bare_labels

    return _search_labels(result_text, LABEL_BARE_RE)


def aggregate_labels(
    labels: list[str],
    mode: str,
    fallback: str = DEFAULT_FALLBACK_LABEL,
) -> str:
    if not labels:
        return fallback
    if len(labels) == 1:
        return labels[0]

    class_ids = [LABEL2ID[label] for label in labels]
    if mode == "first":
        return labels[0]
    if mode == "last":
        return labels[-1]
    if mode == "mean":
        return ID2LABEL[int(round(np.mean(class_ids)))]
    raise ValueError(f"Unknown multi-label aggregation mode: {mode}")


def label_to_class_id(label) -> int:
    """Same fallback as helper() in classify_tta_original.py."""
    if pd.isna(label) or not isinstance(label, str):
        return 5
    return LABEL2ID.get(label, 5)


def compute_mabe(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Absolute Bin Error: mean |idx(pred) - idx(true)| over ordinal 12 bins."""
    yt = y_true.map(label_to_class_id).to_numpy(dtype=np.float64)
    yp = y_pred.map(label_to_class_id).to_numpy(dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


def generate_binary(label) -> int:
    if pd.isna(label) or not isinstance(label, str):
        return 0
    if label.startswith("D"):
        return 0
    if label.startswith("U"):
        return 1
    return 0


def assign_ground_truth_from_ts(df: pd.DataFrame, ts_path: Path, market: str | None) -> pd.DataFrame:
    ts = pd.read_pickle(ts_path)
    ts = ts.rename(columns={"Date": "date", "Symbol": "symbol", "daily_return_bins": "ground_truth"})
    ts["date"] = ts["date"].map(normalize_date)
    ts["symbol"] = ts["symbol"].astype(str)
    if market == "csi100":
        ts["symbol"] = ts["symbol"].map(lambda x: normalize_symbol(x, "csi100"))

    out = df.copy()
    out["date"] = out["date"].map(normalize_date)
    out["symbol"] = out["symbol"].map(lambda x: normalize_symbol(x, market))

    merged = out.drop(columns=["ground_truth"], errors="ignore").merge(
        ts[["date", "symbol", "ground_truth"]].drop_duplicates(subset=["date", "symbol"]),
        on=["date", "symbol"],
        how="left",
    )
    return merged


def add_predictions(
    df: pd.DataFrame,
    multi_label_mode: str,
    header_chars: int,
    tail_chars: int = DEFAULT_TAIL_CHARS,
    fallback_label: str = DEFAULT_FALLBACK_LABEL,
) -> pd.DataFrame:
    out = df.copy()
    out["extracted_labels"] = out["result"].apply(
        lambda x: extract_labels_from_result(
            x,
            header_chars=header_chars,
            tail_chars=tail_chars,
        )
    )
    out["extracted_labels_str"] = out["extracted_labels"].apply(
        lambda labels: "|".join(labels) if labels else ""
    )
    out["used_fallback"] = out["extracted_labels"].apply(lambda labels: len(labels) == 0)
    out["predicted_category"] = out["extracted_labels"].apply(
        lambda labels: aggregate_labels(labels, multi_label_mode, fallback=fallback_label)
    )
    return out


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    valid = df[df["ground_truth"].isin(LABELS) & df["predicted_category"].isin(LABELS)].copy()
    if valid.empty:
        return {
            "rows_total": float(len(df)),
            "rows_eval": 0.0,
            "rows_unknown_pred": float(df.get("used_fallback", pd.Series(dtype=bool)).sum()),
            "rows_fallback_pred": float(df.get("used_fallback", pd.Series(dtype=bool)).sum()),
            "rows_missing_gt": float(df["ground_truth"].isna().sum()),
            "accuracy": np.nan,
            "precision_weighted": np.nan,
            "recall_weighted": np.nan,
            "f1_weighted": np.nan,
            "f1_macro": np.nan,
            "mcc": np.nan,
            "mabe": np.nan,
            "binary_accuracy": np.nan,
            "binary_f1_macro": np.nan,
        }

    y_true = valid["ground_truth"].tolist()
    y_pred = valid["predicted_category"].tolist()
    y_true_bin = valid["ground_truth"].map(generate_binary).tolist()
    y_pred_bin = valid["predicted_category"].map(generate_binary).tolist()

    return {
        "rows_total": float(len(df)),
        "rows_eval": float(len(valid)),
        "rows_unknown_pred": float(df.get("used_fallback", pd.Series(dtype=bool)).sum()),
        "rows_fallback_pred": float(df.get("used_fallback", pd.Series(dtype=bool)).sum()),
        "rows_missing_gt": float(df["ground_truth"].isna().sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(
            valid["ground_truth"].map(label_to_class_id),
            valid["predicted_category"].map(label_to_class_id),
        ),
        "mabe": compute_mabe(valid["ground_truth"], valid["predicted_category"]),
        "binary_accuracy": accuracy_score(y_true_bin, y_pred_bin),
        "binary_f1_macro": f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0),
    }


def print_metrics(name: str, metrics: dict[str, float], multi_label_mode: str) -> None:
    print(f"\n=== {name} ===")
    print(
        f"rows={int(metrics['rows_eval'])}/{int(metrics['rows_total'])} "
        f"(fallback_pred={int(metrics['rows_fallback_pred'])}, missing_gt={int(metrics['rows_missing_gt'])})"
    )
    if metrics["rows_eval"] == 0:
        print("No valid rows for evaluation.")
        return

    print(f"Multi-class Accuracy: {metrics['accuracy']:.6f}")
    print(f"Multi-class Precision (weighted): {metrics['precision_weighted']:.6f}")
    print(f"Multi-class Recall (weighted): {metrics['recall_weighted']:.6f}")
    print(f"Multi-class F1 Score (weighted): {metrics['f1_weighted']:.6f}")
    print(f"Multi-class F1 Score (macro): {metrics['f1_macro']:.6f}")
    print(f"MCC: {metrics['mcc']:.6f}")
    print(f"MABE: {metrics['mabe']:.6f}")
    print(f"Binary Direction Accuracy: {metrics['binary_accuracy']:.6f}")
    print(f"Binary Direction F1 (macro): {metrics['binary_f1_macro']:.6f}")
    print(f"Multi-label aggregation: {multi_label_mode}")


def discover_suite_csvs(suite_dir: Path) -> list[Path]:
    files = sorted(suite_dir.glob("*.csv"))
    return [p for p in files if re.match(r"0[3456]_", p.name)]


def process_one_file(
    input_csv: Path,
    output_csv: Path | None,
    ts_path: Path,
    multi_label_mode: str,
    header_chars: int,
    tail_chars: int = DEFAULT_TAIL_CHARS,
    fallback_label: str = DEFAULT_FALLBACK_LABEL,
) -> dict[str, float]:
    market = infer_market(input_csv)
    df = pd.read_csv(input_csv)
    if df.duplicated(subset=["symbol", "date"]).any():
        n_before = len(df)
        df = df.drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
        print(f"Deduped {input_csv.name}: {n_before} -> {len(df)} rows (keep=last)")
    df = assign_ground_truth_from_ts(df, ts_path, market)
    df = add_predictions(
        df,
        multi_label_mode=multi_label_mode,
        header_chars=header_chars,
        tail_chars=tail_chars,
        fallback_label=fallback_label,
    )
    metrics = compute_metrics(df)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_cols = [
            "symbol",
            "date",
            "ground_truth",
            "predicted_category",
            "extracted_labels_str",
            "used_fallback",
        ]
        df[out_cols].to_csv(output_csv, index=False, encoding="utf-8-sig")

    return metrics


def run(args: argparse.Namespace) -> None:
    if args.input_csv:
        input_files = [Path(args.input_csv)]
    else:
        suite_dir = Path(args.suite_dir) if args.suite_dir else _default_suite_dir()
        input_files = discover_suite_csvs(suite_dir)
        if not input_files:
            raise FileNotFoundError(f"No 03/04/05/06 csv files found under: {suite_dir}")

    output_dir = Path(args.output_dir) if args.output_dir else None
    summary_rows = []

    for input_csv in input_files:
        ts_dir = Path(args.ts_dir) if args.ts_dir else _default_ts_dir()
        ts_path = Path(args.ts_pkl) if args.ts_pkl else default_ts_path(input_csv, ts_dir)
        if not ts_path.exists():
            raise FileNotFoundError(f"ts pickle not found: {ts_path}")

        if output_dir is not None:
            output_csv = output_dir / f"{input_csv.stem}_direct_eval.csv"
        elif args.output_csv and len(input_files) == 1:
            output_csv = Path(args.output_csv)
        else:
            output_csv = input_csv.with_name(f"{input_csv.stem}_direct_eval.csv")

        metrics = process_one_file(
            input_csv=input_csv,
            output_csv=output_csv,
            ts_path=ts_path,
            multi_label_mode=args.multi_label_mode,
            header_chars=args.header_chars,
            tail_chars=args.tail_chars,
            fallback_label=args.fallback_label,
        )
        print_metrics(input_csv.name, metrics, args.multi_label_mode)
        if output_csv is not None:
            print(f"Saved: {output_csv}")

        summary_rows.append(
            {
                "input_csv": str(input_csv),
                "output_csv": str(output_csv) if output_csv is not None else "",
                "ts_pkl": str(ts_path),
                **metrics,
                "multi_label_mode": args.multi_label_mode,
            }
        )

    if len(summary_rows) > 1:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = (
            Path(args.summary_csv)
            if args.summary_csv
            else (output_dir or input_files[0].parent) / "direct_inference_summary.csv"
        )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"\nSummary saved: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Directly parse predicted bins from result text and evaluate against ground_truth."
    )
    parser.add_argument(
        "--input_csv",
        default=None,
        help="Single input csv. If omitted, process 03/04/05/06 csv files under --suite_dir.",
    )
    parser.add_argument(
        "--suite_dir",
        default=None,
        help="Directory containing baseline result csv files. Default: output/",
    )
    parser.add_argument(
        "--ts_pkl",
        default=None,
        help="Override ts pickle path. Default: infer csi100/ndx100 from input filename.",
    )
    parser.add_argument(
        "--ts_dir",
        default=None,
        help="Directory with ts pickles. Default: data/",
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Output csv for single --input_csv mode.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for per-file *_direct_eval.csv in batch mode.",
    )
    parser.add_argument(
        "--summary_csv",
        default=None,
        help="Summary metrics csv path for batch mode.",
    )
    parser.add_argument(
        "--multi_label_mode",
        choices=["mean", "first", "last"],
        default="mean",
        help="How to collapse multiple extracted labels (e.g. $U1$ and $U2$).",
    )
    parser.add_argument(
        "--header_chars",
        type=int,
        default=400,
        help="Parse labels in the first N chars of result.",
    )
    parser.add_argument(
        "--tail_chars",
        type=int,
        default=DEFAULT_TAIL_CHARS,
        help="Also parse labels in the last N chars (many models put prediction at the end).",
    )
    parser.add_argument(
        "--fallback_label",
        default=DEFAULT_FALLBACK_LABEL,
        choices=LABELS,
        help="Default label when no bin can be parsed from result text.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
