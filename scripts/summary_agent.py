import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

THREAD_LOCAL = threading.local()
CHECKPOINT_LOCK = threading.Lock()


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def load_input_table(path: str, language: str) -> pd.DataFrame:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Input not found: {src}")

    if src.suffix.lower() == ".csv":
        df = pd.read_csv(src)
    elif src.suffix.lower() in {".pkl", ".pickle"}:
        df = pd.read_pickle(src)
    else:
        raise ValueError(f"Unsupported input format: {src}")

    if language == "en":
        mapping = {
            "title": _pick_column(df, ["Title", "title"]),
            "description": _pick_column(df, ["Description", "description"]),
            "long_description": _pick_column(df, ["Long description", "long description", "Long Description"]),
            "published time": _pick_column(df, ["published time", "Published time", "date"]),
            "symbol": _pick_column(df, ["Symbol", "symbol"]),
            "url": _pick_column(df, ["url", "URL"]),
        }
        required = ["title", "description", "long_description", "published time", "symbol", "url"]
        missing = [k for k in required if mapping[k] is None]
        if missing:
            raise ValueError(f"Missing required English columns: {missing}. Got: {list(df.columns)}")

        return pd.DataFrame(
            {
                "title": df[mapping["title"]],
                "description": df[mapping["description"]],
                "long_description": df[mapping["long_description"]],
                "published time": df[mapping["published time"]].astype(str).str.strip(),
                "symbol": df[mapping["symbol"]].astype(str).str.strip().str.upper(),
                "url": df[mapping["url"]].astype(str).str.strip(),
            }
        )

    mapping = {
        "title": _pick_column(df, ["title"]),
        "content": _pick_column(df, ["content"]),
        "date": _pick_column(df, ["date"]),
        "symbol": _pick_column(df, ["Company Symbol", "symbol"]),
        "url": _pick_column(df, ["url"]),
    }
    required = ["title", "content", "date", "symbol", "url"]
    missing = [k for k in required if mapping[k] is None]
    if missing:
        raise ValueError(f"Missing required Chinese columns: {missing}. Got: {list(df.columns)}")

    return pd.DataFrame(
        {
            "title": df[mapping["title"]],
            "content": df[mapping["content"]],
            "date": df[mapping["date"]].astype(str).str.strip(),
            "symbol": df[mapping["symbol"]].astype(str).str.strip(),
            "url": df[mapping["url"]].astype(str).str.strip(),
        }
    )


def filter_by_date(df: pd.DataFrame, date_col: str, start_date: str, end_date: str) -> pd.DataFrame:
    dates = df[date_col].astype(str).str.replace(r"\D", "", regex=True)
    mask = (dates >= str(start_date)) & (dates < str(end_date))
    return df.loc[mask].reset_index(drop=True)


def truncate_text(text: str, max_chars: int) -> str:
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + " ...[truncated]"


def is_yahoo_input(text_path: str) -> bool:
    return "yahoo" in Path(text_path).name.lower()


def resolve_use_long_description(args: argparse.Namespace) -> bool:
    if args.source_format == "yahoo":
        return False
    if args.source_format == "full":
        return True
    return not is_yahoo_input(args.text_path)


def build_prompt_en(row: dict, max_input_chars: int, use_long_description: bool) -> str:
    title = truncate_text(row["title"], 500)
    if not use_long_description:
        desc_budget = max(0, max_input_chars - len(title) - 20)
        description = truncate_text(row["description"], desc_budget)
        return f"Title: {title}\nDescription: {description}\n"

    description = truncate_text(row["description"], 800)
    long_budget = max(0, max_input_chars - len(title) - len(description) - 40)
    long_description = truncate_text(row["long_description"], long_budget)
    return (
        f"Title: {title}\n"
        f"Description: {description}\n"
        f"Long Description: {long_description}\n"
    )


def build_prompt_zh(row: dict, max_input_chars: int) -> str:
    content = truncate_text(row["content"], max_input_chars)
    title = truncate_text(row["title"], 500)
    return f"标题: {title}\n内容: {content}\n"


def build_messages(language: str, prompt_text: str) -> list[dict]:
    if language == "en":
        return [
            {
                "role": "system",
                "content": (
                    "Help me summarize the given news. "
                    'Please list at least two entities that are unique nouns after the summarization under "Key Entities:".'
                ),
            },
            {"role": "user", "content": prompt_text},
        ]
    return [
        {
            "role": "system",
            "content": (
                "帮我用中文总结下列新闻。"
                "请在总结后在新的一行内列出至少两个独特的名词实体，作为“关键实体”。"
            ),
        },
        {"role": "user", "content": prompt_text},
    ]


def get_thread_session() -> requests.Session:
    session = getattr(THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        THREAD_LOCAL.session = session
    return session


def post_chat(args: argparse.Namespace, messages: list[dict]) -> str:
    url = f"{args.vllm_base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": args.vllm_model,
        "messages": messages,
        "temperature": args.vllm_temperature,
        "top_p": args.vllm_top_p,
        "max_tokens": args.vllm_max_tokens,
    }
    response = get_thread_session().post(
        url,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=args.vllm_timeout,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def summarize_row(idx: int, row_dict: dict, args: argparse.Namespace) -> dict:
    if args.language == "en":
        prompt = build_prompt_en(row_dict, args.max_input_chars, args.use_long_description)
        published_time = row_dict["published time"]
    else:
        prompt = build_prompt_zh(row_dict, args.max_input_chars)
        published_time = row_dict["date"]

    messages = build_messages(args.language, prompt)
    last_err: Exception | None = None
    for attempt in range(args.retries + 1):
        try:
            answer = post_chat(args, messages)
            return {
                "idx": idx,
                "published time": published_time,
                "symbol": row_dict["symbol"],
                "llm_reply": answer,
                "url": row_dict["url"],
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < args.retries:
                time.sleep(args.retry_backoff_s * (attempt + 1))

    raise RuntimeError(f"row={idx} url={row_dict.get('url')} failed: {last_err}") from last_err


def save_result(df: pd.DataFrame, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_pickle(out)


def run_concurrent(text_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows_by_idx: dict[int, dict] = {}
    completed = 0
    failed = 0

    # Use dict records instead of itertuples(): column names with spaces
    # (e.g. "published time") are mangled by namedtuple._asdict().
    row_records = text_df.to_dict(orient="records")
    total = len(row_records)
    row_iter = enumerate(row_records)
    pending: set = set()
    last_heartbeat = time.time()
    start_ts = time.time()

    def submit_next(executor: ThreadPoolExecutor) -> None:
        try:
            idx, row = next(row_iter)
        except StopIteration:
            return
        pending.add(executor.submit(summarize_row, idx, row, args))

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        for _ in range(min(args.concurrency, total)):
            submit_next(executor)

        with tqdm(total=total, desc="Summarizing") as pbar:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        result = future.result()
                        rows_by_idx[result.pop("idx")] = result
                    except Exception as exc:  # noqa: BLE001
                        failed += 1
                        print(f"\n[warn] request failed: {exc}")
                    else:
                        completed += 1
                        if args.save_every > 0 and completed % args.save_every == 0:
                            partial = [rows_by_idx[i] for i in sorted(rows_by_idx)]
                            with CHECKPOINT_LOCK:
                                save_result(pd.DataFrame(partial), args.result_path)
                    pbar.update(1)
                    submit_next(executor)

                now = time.time()
                if now - last_heartbeat >= args.heartbeat_seconds:
                    elapsed = now - start_ts
                    rate = completed / elapsed if elapsed > 0 else 0.0
                    print(
                        f"\n[heartbeat] completed={completed}/{total} "
                        f"in_flight={len(pending)} failed={failed} "
                        f"rate={rate:.2f}/s elapsed={elapsed/60:.1f}min"
                    )
                    last_heartbeat = now

    if completed == 0:
        raise RuntimeError("All requests failed; no rows summarized.")

    ordered = [rows_by_idx[i] for i in range(len(text_df)) if i in rows_by_idx]
    return pd.DataFrame(ordered)


def main(args: argparse.Namespace) -> None:
    text_df = load_input_table(args.text_path, args.language)
    date_col = "date" if args.language == "zh" else "published time"
    text_df = filter_by_date(text_df, date_col, args.start_date, args.end_date)

    if args.max_rows > 0:
        text_df = text_df.head(args.max_rows).reset_index(drop=True)

    if text_df.empty:
        raise ValueError(
            f"No rows after date filter [{args.start_date}, {args.end_date}) from {args.text_path}"
        )

    args.use_long_description = resolve_use_long_description(args)
    prompt_fields = (
        "title+description+long_description"
        if args.use_long_description
        else "title+description"
    )

    print(
        f"[summary] input={args.text_path} rows={len(text_df)} language={args.language} "
        f"source_format={args.source_format} prompt_fields={prompt_fields} "
        f"concurrency={args.concurrency} max_input_chars={args.max_input_chars} "
        f"vllm={args.vllm_base_url} model={args.vllm_model}"
    )
    print(
        "[note] tqdm only advances when a request fully returns. "
        "If vLLM keeps receiving calls but the bar is frozen, in-flight requests are still running."
    )

    res_df = run_concurrent(text_df, args)
    save_result(res_df, args.result_path)
    print(f"[done] saved {len(res_df)} rows -> {args.result_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize news CSV with concurrent vLLM requests.")
    parser.add_argument(
        "--text_path",
        default="data/yahoo_nasdaq_news_merged.csv",
        help="Input news CSV (.csv recommended; .pkl also supported).",
    )
    parser.add_argument(
        "--result_path",
        default="data/news_llama3/ndx100_summary_merged.pkl",
        help="Output summary table (.pkl or .csv).",
    )
    parser.add_argument("--start_date", default="20240701", help="Inclusive start date, YYYYMMDD.")
    parser.add_argument("--end_date", default="20260101", help="Exclusive end date, YYYYMMDD.")
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    parser.add_argument(
        "--source_format",
        choices=["auto", "yahoo", "full"],
        default="auto",
        help="auto: use title+description only for yahoo_* inputs; "
        "yahoo: title+description; full: include long description.",
    )
    parser.add_argument("--max_rows", type=int, default=0, help="Process only first N rows (0 = all).")
    parser.add_argument("--save_every", type=int, default=500, help="Checkpoint every N completed rows.")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent vLLM requests.")
    parser.add_argument(
        "--max_input_chars",
        type=int,
        default=6000,
        help="Truncate news text before sending to vLLM to avoid hung long-context requests.",
    )
    parser.add_argument(
        "--heartbeat_seconds",
        type=int,
        default=60,
        help="Print progress heartbeat even when tqdm does not advance.",
    )

    parser.add_argument("--vllm_base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm_model", default="meta-llama-3-8b-instruct")
    parser.add_argument("--vllm_max_tokens", type=int, default=400)
    parser.add_argument("--vllm_temperature", type=float, default=0.1)
    parser.add_argument("--vllm_top_p", type=float, default=0.9)
    parser.add_argument("--vllm_timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry_backoff_s", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
