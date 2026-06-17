"""Feature parsing and construction for MATA test-time adaptation."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["D5+", "D5", "D4", "D3", "D2", "D1", "U1", "U2", "U3", "U4", "U5", "U5+"]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
ID2LABEL = {i: x for i, x in enumerate(LABELS)}

ASPECT_COLUMNS = [
    "Market Share",
    "Company Strategies",
    "Products Performance",
    "Industry Status",
    "Investor Sentiment",
    "Stock Risk",
    "Competitor Status",
    "Supplier Status",
    "Innovation Sustainability",
]
DIGIT_COLUMNS = [f"{c}_digit" for c in ASPECT_COLUMNS]
END_TOKEN = "end_token_that_never_meet"

Q_BLOCK_RE = re.compile(r"\[Q(\d+)\]", re.IGNORECASE)
SIGNAL_RE = re.compile(r"Signal:\s*([A-Za-z_]+)", re.IGNORECASE)


def label_to_class_id(x) -> int:
    if pd.isna(x) or not isinstance(x, str):
        return 5
    for i, name in enumerate(LABELS):
        if x == name:
            return i
    return 5


def _normalize_signal_token(raw: str) -> str:
    token = (raw or "").strip().lower()
    aliases = {
        "pos": "positive",
        "neg": "negative",
        "neu": "neutral",
        "not_mentioned": "notmentioned",
        "not-mentioned": "notmentioned",
        "n/a": "notapplicable",
        "na": "notapplicable",
    }
    return aliases.get(token, token)


def remove_word_and_filter_letters(text: str, phrase: str, end_phrase: str) -> str:
    lines = text.split("\n") if isinstance(text, str) else []
    container: list[str] = []
    flag = 0
    for line in lines:
        if phrase.lower() in line.lower():
            flag = 1
        if end_phrase.lower() in line.lower():
            flag = 0
        if flag:
            container.append(line.lower())
    merged = "".join(container) if container else "None"
    merged = re.sub(r"\b" + re.escape(phrase) + r"\b", "", merged, flags=re.IGNORECASE)
    return "".join(c for c in merged if c.isalpha())


def category_label(result_text: str, phrase: str, end_phrase: str) -> str:
    temp = remove_word_and_filter_letters(result_text, phrase, end_phrase)
    for item in [
        "positive",
        "negative",
        "neutral",
        "mixed",
        "high",
        "low",
        "notmentioned",
        "notapplicable",
    ]:
        if item in temp:
            return item
    return "neutral_default"


def generating_digit(label: str) -> int:
    if label in ["neutral", "neutral_default", "mixed", "moderate", "notmentioned", "notapplicable"]:
        return 2
    if label in ["positive", "low"]:
        return 3
    if label in ["negative", "high"]:
        return 1
    return 2


def parse_qblock_aspect_labels(result_text: str) -> list[str]:
    if not isinstance(result_text, str) or not result_text.strip():
        return ["neutral_default"] * len(ASPECT_COLUMNS)

    parts = Q_BLOCK_RE.split(result_text)
    q_signals: dict[int, str] = {}
    idx = 1
    while idx + 1 < len(parts):
        try:
            q_num = int(parts[idx])
        except ValueError:
            idx += 2
            continue
        content = parts[idx + 1]
        match = SIGNAL_RE.search(content)
        if match and 1 <= q_num <= len(ASPECT_COLUMNS):
            q_signals[q_num] = _normalize_signal_token(match.group(1))
        idx += 2

    return [q_signals.get(i, "neutral_default") for i in range(1, len(ASPECT_COLUMNS) + 1)]


def is_qblock_result_format(result_text: str) -> bool:
    return isinstance(result_text, str) and bool(Q_BLOCK_RE.search(result_text))


def _legacy_labels_for_row(result_text: str) -> list[str]:
    labels: list[str] = []
    for i, col in enumerate(ASPECT_COLUMNS):
        end = ASPECT_COLUMNS[i + 1] if i < len(ASPECT_COLUMNS) - 1 else END_TOKEN
        labels.append(category_label(result_text, col, end))
    return labels


def parse_aspect_labels(result_text: str) -> list[str]:
    if is_qblock_result_format(result_text):
        return parse_qblock_aspect_labels(result_text)
    return _legacy_labels_for_row(result_text)


def add_digit_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "result" not in out.columns:
        raise ValueError("Input dataframe must contain a 'result' column.")
    parsed = out["result"].apply(parse_aspect_labels)
    for i, col in enumerate(ASPECT_COLUMNS):
        out[f"{col}_reply"] = parsed.apply(lambda labels, j=i: labels[j])
        out[f"{col}_digit"] = out[f"{col}_reply"].apply(generating_digit)
    return out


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


def resolve_market(input_csv: Path, ts_pkl: Path, market: str | None) -> str | None:
    if market:
        return market
    return infer_market(input_csv) or infer_market(ts_pkl)


def default_ts_path(input_csv: Path, ts_dir: Path) -> Path:
    market = infer_market(input_csv)
    if market is None:
        raise ValueError(f"Cannot infer market from filename: {input_csv.name}")
    return ts_dir / f"{market}_ts.pkl"


def prepare_input_frame(df: pd.DataFrame, market: str | None) -> pd.DataFrame:
    out = df.copy()
    out["date"] = out["date"].map(normalize_date)
    out["symbol"] = out["symbol"].map(lambda s: normalize_symbol(s, market))
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def load_ts_frame(ts_path: Path, market: str | None) -> pd.DataFrame:
    ts = pd.read_pickle(ts_path)
    ts = ts.rename(columns={"Date": "date", "Symbol": "symbol"})
    ts["date"] = ts["date"].map(normalize_date)
    ts["symbol"] = ts["symbol"].map(lambda s: normalize_symbol(s, market))
    keep = ["date", "symbol", "daily_return", "daily_return_bins"]
    return ts[keep].drop_duplicates(subset=["date", "symbol"])


def assign_ground_truth_from_ts(df: pd.DataFrame, ts_path: Path, market: str | None) -> pd.DataFrame:
    ts = load_ts_frame(ts_path, market)
    out = df.merge(ts[["date", "symbol", "daily_return_bins"]], on=["date", "symbol"], how="left")
    out["ground_truth"] = out["daily_return_bins"]
    return out.drop(columns=["daily_return_bins"])


def attach_ts_context(df: pd.DataFrame, ts_path: Path, market: str | None) -> pd.DataFrame:
    ts = load_ts_frame(ts_path, market)
    out = df.merge(ts, on=["date", "symbol"], how="left")
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
    out["prev_daily_return"] = out.groupby("symbol")["daily_return"].shift(1)
    out["prev_bin_label"] = out.groupby("symbol")["daily_return_bins"].shift(1)
    out["prev_bin_id"] = out["prev_bin_label"].map(label_to_class_id).astype(float)
    out["ret_mean_5d"] = (
        out.groupby("symbol")["daily_return"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    )
    return out


def _cross_section_rank(series: pd.Series) -> pd.Series:
    if len(series) <= 1:
        return pd.Series(0.5, index=series.index, dtype=np.float32)
    return series.rank(method="average", pct=True).astype(np.float32)


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    digits = df[DIGIT_COLUMNS].to_numpy(dtype=np.float32)
    pos = (digits == 3).sum(axis=1, keepdims=True).astype(np.float32)
    neg = (digits == 1).sum(axis=1, keepdims=True).astype(np.float32)
    net = ((pos - neg) / 9.0).astype(np.float32)

    rank_blocks = []
    tmp = df[["date"] + DIGIT_COLUMNS].copy()
    for col in DIGIT_COLUMNS:
        r = tmp.groupby("date")[col].transform(_cross_section_rank)
        rank_blocks.append(r.to_numpy(dtype=np.float32).reshape(-1, 1))
    ranks = np.concatenate(rank_blocks, axis=1)

    prev_ret = df["prev_daily_return"].fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    prev_bin = (df["prev_bin_id"].fillna(5.0) / 11.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    ret5 = df["ret_mean_5d"].fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)

    return np.concatenate([digits, pos, neg, net, ranks, prev_ret, prev_bin, ret5], axis=1).astype(np.float32)
