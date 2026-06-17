"""
MATA rolling adaptation: HistGradientBoosting on extended (46-dim) features.

For each test day, fit on the preceding ``lookback_days`` labeled trading days
(default: daily refit via ``--retrain_interval 1``). Use ``--retrain_interval never``
for frozen-head ablation (STEPS + Frozen MATA).
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:
    from contextlib import nullcontext as _threadpool_limits  # type: ignore
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.pipeline import Pipeline
from tqdm import tqdm

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import mata_features as feats  # noqa: E402

LABELS = feats.LABELS
LABEL2ID = feats.LABEL2ID
CLASS_IDS = np.arange(len(LABELS), dtype=np.float64)
_RANK_COLS = [f"{c}_cs_rank" for c in feats.DIGIT_COLUMNS]
_LAG_COLS = [f"ret_lag_{k}" for k in range(2, 6)] + ["ret_vol_5d"]
EXTENDED_FEAT_DIM = 46


def extend_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    g = out.sort_values(["symbol", "date"]).groupby("symbol")["daily_return"]
    for k in range(2, 6):
        out[f"ret_lag_{k}"] = g.shift(k)
    out["ret_vol_5d"] = g.transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())
    return out.fillna({c: 0.0 for c in _LAG_COLS})


def attach_extended_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = extend_ts_features(df)
    for col in feats.DIGIT_COLUMNS:
        out[f"{col}_cs_rank"] = out.groupby("date")[col].transform(
            lambda s: s.rank(method="average", pct=True) if len(s) > 1 else 0.5
        )
    return out


def build_extended_matrix(df: pd.DataFrame) -> np.ndarray:
    digits = df[feats.DIGIT_COLUMNS].to_numpy(dtype=np.int64)
    n = len(df)
    onehot = np.zeros((n, 27), dtype=np.float32)
    col_idx = np.arange(9) * 3 + np.clip(digits - 1, 0, 2)
    rows_idx = np.repeat(np.arange(n), 9)
    valid = np.isin(digits, (1, 2, 3)).ravel()
    onehot[rows_idx[valid], col_idx.ravel()[valid]] = 1.0

    pos = (digits == 3).sum(axis=1, keepdims=True).astype(np.float32)
    neg = (digits == 1).sum(axis=1, keepdims=True).astype(np.float32)
    net = ((pos - neg) / 9.0).astype(np.float32)

    pret = df["prev_daily_return"].fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    r5 = df["ret_mean_5d"].fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    rvol = df["ret_vol_5d"].fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    lags = df[[f"ret_lag_{k}" for k in range(2, 6)]].fillna(0.0).to_numpy(dtype=np.float32)

    if _RANK_COLS[0] in df.columns:
        ranks = df[_RANK_COLS].fillna(0.5).to_numpy(dtype=np.float32)
    else:
        tmp = df[["date"] + feats.DIGIT_COLUMNS].copy()
        rank_blocks = []
        for col in feats.DIGIT_COLUMNS:
            r = tmp.groupby("date")[col].transform(
                lambda s: s.rank(method="average", pct=True) if len(s) > 1 else 0.5
            )
            rank_blocks.append(r.to_numpy(dtype=np.float32).reshape(-1, 1))
        ranks = np.concatenate(rank_blocks, axis=1)

    return np.concatenate([onehot, pos, neg, net, pret, r5, rvol, lags, ranks], axis=1).astype(np.float32)


@dataclass
class RollingCache:
    dates: list[str]
    day_row_idx: dict[str, np.ndarray]
    x_full: np.ndarray
    y_full: np.ndarray
    symbols: np.ndarray
    ground_truths: np.ndarray
    daily_returns: np.ndarray


def build_rolling_cache(df: pd.DataFrame) -> RollingCache:
    work = attach_extended_feature_columns(
        df.sort_values(["date", "symbol"]).reset_index(drop=True)
    )
    x_full = build_extended_matrix(work)
    y_full = work["ground_truth"].map(feats.label_to_class_id).to_numpy(dtype=np.int64)
    dates = sorted(work["date"].unique().tolist())
    day_row_idx = {d: g.index.to_numpy(dtype=np.int64) for d, g in work.groupby("date", sort=True)}
    return RollingCache(
        dates=dates,
        day_row_idx=day_row_idx,
        x_full=x_full,
        y_full=y_full,
        symbols=work["symbol"].to_numpy(),
        ground_truths=work["ground_truth"].to_numpy(),
        daily_returns=work["daily_return"].to_numpy(dtype=np.float64),
    )


def build_hgb_head(seed: int) -> Pipeline:
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=50,
        learning_rate=0.1,
        class_weight="balanced",
        random_state=seed,
    )
    return Pipeline([("clf", clf)])


def scores_for_pipe(pipe: Pipeline, x: np.ndarray, n_classes: int) -> np.ndarray:
    clf = pipe.named_steps["clf"]
    classes = clf.classes_
    out = np.zeros((len(x), n_classes), dtype=np.float64)
    proba = pipe.predict_proba(x)
    for k, c in enumerate(classes):
        out[:, int(c)] = proba[:, k]
    return out


def parse_retrain_interval(value: str) -> int | None:
    raw = value.strip().lower()
    if raw in {"never", "frozen", "none", "inf"}:
        return None
    n = int(raw)
    if n < 1:
        raise ValueError(f"retrain_interval must be >= 1 or never/frozen; got {value!r}")
    return n


def retrain_interval_label(interval: int | None) -> str:
    return "never" if interval is None else str(interval)


def _fit_pipe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    min_train: int,
) -> tuple[Pipeline | None, int | None]:
    if len(np.unique(y_tr)) < 2 or len(x_tr) < min_train:
        maj = int(pd.Series(y_tr).value_counts().idxmax()) if len(y_tr) else 0
        return None, maj
    pipe = build_hgb_head(seed)
    pipe.fit(x_tr, y_tr)
    return pipe, None


def _predict_scores(
    x_te: np.ndarray,
    pipe: Pipeline | None,
    maj: int | None,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    if pipe is not None:
        sc = scores_for_pipe(pipe, x_te, n_classes)
        pred_id = sc.argmax(axis=1)
        exp_score = sc @ CLASS_IDS
        return pred_id, exp_score
    maj_id = 0 if maj is None else int(maj)
    pred_id = np.full(len(x_te), maj_id, dtype=np.int64)
    return pred_id, pred_id.astype(np.float64)


def _fit_predict_day(
    day_i: int,
    cache: RollingCache,
    lookback: int,
    min_train: int,
    seed: int,
    n_classes: int,
    *,
    cached_pipe: Pipeline | None = None,
    cached_maj: int | None = None,
    retrain: bool = True,
) -> tuple[list[dict], Pipeline | None, int | None]:
    train_dates = cache.dates[max(0, day_i - lookback):day_i]
    cur = cache.dates[day_i]
    tr_idx = np.concatenate([cache.day_row_idx[d] for d in train_dates]) if train_dates else np.array([], dtype=np.int64)
    te_idx = cache.day_row_idx[cur]
    if tr_idx.size == 0 or te_idx.size == 0:
        return [], cached_pipe, cached_maj

    x_tr = cache.x_full[tr_idx]
    y_tr = cache.y_full[tr_idx]
    x_te = cache.x_full[te_idx]

    pipe, maj = cached_pipe, cached_maj
    if retrain or (pipe is None and maj is None):
        pipe, maj = _fit_pipe(x_tr, y_tr, seed, min_train)

    pred_id, exp_score = _predict_scores(x_te, pipe, maj, n_classes)

    symbols = cache.symbols[te_idx]
    gts = cache.ground_truths[te_idx]
    rets = cache.daily_returns[te_idx]
    rows = [
        {
            "symbol": symbols[j],
            "date": cur,
            "ground_truth": gts[j],
            "predicted_category": LABELS[int(pred_id[j])],
            "expected_score": float(exp_score[j]),
            "daily_return": float(rets[j]) if np.isfinite(rets[j]) else np.nan,
        }
        for j in range(len(te_idx))
    ]
    return rows, pipe, maj


def _should_retrain(
    day_i: int,
    last_fit_i: int | None,
    retrain_interval: int | None,
    has_model: bool,
) -> bool:
    if not has_model:
        return True
    if retrain_interval is None:
        return False
    if last_fit_i is None:
        return True
    return (day_i - last_fit_i) >= retrain_interval


def rolling_predict(
    df: pd.DataFrame,
    lookback: int,
    min_train: int,
    seed: int,
    *,
    n_jobs: int = 1,
    cache: RollingCache | None = None,
    retrain_interval: int | None = 1,
) -> pd.DataFrame:
    if cache is None:
        cache = build_rolling_cache(df)
    n_classes = len(LABELS)
    day_indices = list(range(1, len(cache.dates)))
    interval_tag = retrain_interval_label(retrain_interval)

    if retrain_interval != 1 and n_jobs != 1:
        print(f"[warn] retrain_interval={interval_tag}: forcing n_jobs=1")
        n_jobs = 1

    if n_jobs == 1:
        rows: list[dict] = []
        cached_pipe: Pipeline | None = None
        cached_maj: int | None = None
        last_fit_i: int | None = None
        for i in tqdm(day_indices, desc=f"Rolling HGB (retrain={interval_tag})"):
            has_model = cached_pipe is not None or cached_maj is not None
            retrain = _should_retrain(i, last_fit_i, retrain_interval, has_model)
            day_rows, cached_pipe, cached_maj = _fit_predict_day(
                i,
                cache,
                lookback,
                min_train,
                seed,
                n_classes,
                cached_pipe=cached_pipe,
                cached_maj=cached_maj,
                retrain=retrain,
            )
            if retrain and day_rows:
                last_fit_i = i
            rows.extend(day_rows)
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)

    pbar = tqdm(total=len(day_indices), desc=f"Rolling HGB (n_jobs={n_jobs})")

    def _tracked(i: int):
        result, _, _ = _fit_predict_day(
            i, cache, lookback, min_train, seed, n_classes, retrain=True
        )
        pbar.update(1)
        return result

    with _threadpool_limits(1):
        chunks = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(_tracked)(i) for i in day_indices
        )
    pbar.close()
    rows = [row for chunk in chunks for row in chunk]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def rank_ic(df: pd.DataFrame) -> float:
    ics = []
    for _, g in df.dropna(subset=["daily_return", "expected_score"]).groupby("date"):
        if g["expected_score"].nunique() < 2 or len(g) < 5:
            continue
        ic, _ = spearmanr(g["expected_score"], g["daily_return"])
        if not np.isnan(ic):
            ics.append(ic)
    return float(np.mean(ics)) if ics else float("nan")


def compute_mabe(y_true: pd.Series, y_pred: pd.Series) -> float:
    yt = y_true.map(LABEL2ID).to_numpy(dtype=np.float64)
    yp = y_pred.map(LABEL2ID).to_numpy(dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


def evaluate(out: pd.DataFrame) -> dict:
    yt = out["ground_truth"]
    yp = out["predicted_category"]
    return {
        "rows": len(out),
        "accuracy": accuracy_score(yt, yp),
        "balanced_accuracy": balanced_accuracy_score(yt, yp),
        "f1_macro": f1_score(yt, yp, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(yt.map(LABEL2ID), yp.map(LABEL2ID)),
        "mabe": compute_mabe(yt, yp),
        "rank_ic": rank_ic(out),
        "n_pred_classes": yp.nunique(),
    }


def format_metrics(m: dict) -> str:
    return (
        f"f1_macro={m['f1_macro']:.4f} mcc={m['mcc']:.4f} "
        f"bal_acc={m['balanced_accuracy']:.4f} mabe={m['mabe']:.4f} "
        f"rank_ic={m['rank_ic']:.4f} acc={m['accuracy']:.4f}"
    )


def load_frame(input_csv: Path, ts_dir: Path | None, market: str | None) -> pd.DataFrame:
    if ts_dir is None:
        from paths_config import data_dir
        ts_dir = data_dir()
    ts_path = feats.default_ts_path(input_csv, ts_dir)
    mkt = feats.resolve_market(input_csv, ts_path, market)
    df = pd.read_csv(input_csv)
    df = feats.prepare_input_frame(df, mkt)
    df = feats.assign_ground_truth_from_ts(df, ts_path, mkt)
    df = feats.add_digit_features(df)
    df = feats.attach_ts_context(df, ts_path, mkt)
    df = df[df["ground_truth"].isin(LABELS)].copy()
    return extend_ts_features(df)


def run(args: argparse.Namespace) -> None:
    input_csv = Path(args.input_csv)
    retrain_interval = parse_retrain_interval(args.retrain_interval)
    interval_tag = retrain_interval_label(retrain_interval)

    df = load_frame(input_csv, Path(args.ts_dir) if args.ts_dir else None, args.market)
    print(
        f"[data] {input_csv.name}  rows={len(df)}  feats=extended({EXTENDED_FEAT_DIM}d)  "
        f"retrain_interval={interval_tag}"
    )
    cache = build_rolling_cache(df)
    print(
        f"[cache] precomputed features: {cache.x_full.shape}  days={len(cache.dates)}  "
        f"n_jobs={args.n_jobs}"
    )
    out = rolling_predict(
        df,
        args.lookback_days,
        args.min_train_samples,
        args.seed,
        n_jobs=args.n_jobs,
        cache=cache,
        retrain_interval=retrain_interval,
    )
    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
    m = evaluate(out)
    print(f"[hgb extended lb={args.lookback_days} retrain={interval_tag}] {format_metrics(m)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MATA rolling HistGradientBoosting on extended features (paper default)."
    )
    p.add_argument("--input_csv", default="output/csi100_steps_mata.csv")
    p.add_argument("--output_csv", default=None)
    p.add_argument("--ts_dir", default=None)
    p.add_argument("--market", choices=["csi100", "ndx100"], default=None)
    p.add_argument("--lookback_days", type=int, default=20)
    p.add_argument(
        "--retrain_interval",
        default="1",
        help="Retrain every N trading days (default 1). Use 'never' for frozen MATA ablation.",
    )
    p.add_argument("--min_train_samples", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--n_jobs",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 1))),
        help="Parallel workers for per-day rolling fit (threading). Use 1 to disable.",
    )
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
