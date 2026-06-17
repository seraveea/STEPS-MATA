"""STEPS (Semantic-Temporal Evidence Path Sampling) on temporal knowledge graphs — CSI-100."""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from datasets.utils.logging import disable_progress_bar
from tqdm import tqdm

from utils import (
    BGE_embeder,
    Bert_embeder,
    get_trading_days,
    ll3_instance,
    llama3_70_instance,
    map_dates_to_values,
    pd_format_date,
    vllm_instance,
    x_month_ago,
)
from paths_config import data_dir, output_dir, logs_dir

DATA = data_dir()

sys.path.insert(0, sys.path[0] + "/../")
from models.steps_RAG import steps_rag
from models.noGraph_RAG import normalize_symbol

pd.options.mode.chained_assignment = None
disable_progress_bar()
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


def enable_symbol_parallel(rag_agent):
    rag_agent._stats_lock = threading.Lock()
    rag_agent._embed_lock = threading.Lock()


def run_symbol_task(rag_agent, args, symbol, trading_day, sub_dataset, static_knowledge, date_dict):
    sub_dataset = sub_dataset.copy()
    static_knowledge = static_knowledge.copy()
    return rag_agent.steps_reply(
        symbol, trading_day, sub_dataset, static_knowledge, date_dict, int(args.topk)
    )


def main(args):
    dataset = pd.read_pickle(args.source_path)
    dataset["published time"] = dataset["published time"].apply(lambda x: pd_format_date(x))
    dataset["symbol"] = dataset["symbol"].apply(lambda x: x.strip("'"))
    trading_days_cal = get_trading_days(args.first_trading_day, args.last_trading_day, args.language)
    result_df_list = []
    doc_dict_list = []

    if args.backbone in ("llama3", "vllm"):
        llm = vllm_instance(args) if args.backbone == "vllm" else ll3_instance(args)
    elif args.backbone == "gpt4o":
        llm = args.backbone
    elif args.backbone == "llama3_70":
        llm = llama3_70_instance(args)
    else:
        llm = "no model"

    if args.language == "zh":
        embeder = BGE_embeder(args.device)
        maper = pd.read_csv(DATA / "index_csi100.csv")
        maper["symbol"] = maper["symbol"].str.strip("'")
    else:
        embeder = Bert_embeder()
        maper = pd.read_csv(DATA / "index_nasdaq.csv")

    ts = pd.read_pickle(args.ts_path)
    summary = pd.read_pickle(args.summary_path)

    if args.model_name != "steps":
        raise ValueError(f"exp_graph.py only supports STEPS (--model_name steps); got {args.model_name!r}")

    rag_agent = steps_rag(
        llm, ts, summary, maper, embeder, args.preload_doc_path,
        style=args.style, language=args.language,
        parallel_questions=args.parallel_questions,
        max_tokens=args.vllm_max_tokens,
    )

    symbol_concurrency = max(1, int(args.symbol_concurrency))
    if symbol_concurrency > 1:
        enable_symbol_parallel(rag_agent)
        print(f"[INFO] symbol_concurrency={symbol_concurrency}, parallel_questions={args.parallel_questions}")
        if args.style == "mata":
            est = symbol_concurrency * int(args.parallel_questions)
            print(f"[INFO] estimated peak vLLM requests per trading day: up to {est}")

    if args.language == "zh":
        static_knowledge = pd.read_pickle(DATA / "csi100_static_knowledge.pkl")
    else:
        static_knowledge = pd.read_pickle(DATA / "ndx100_static_knowledge.pkl")

    for trading_day in tqdm(trading_days_cal):
        start_day = x_month_ago(trading_day, int(args.lookback))
        sub_dataset = dataset[
            (dataset["published time"] < trading_day) & (dataset["published time"] > start_day)
        ]
        static_knowledge["published time"] = start_day
        date_dict = map_dates_to_values(start_day, trading_day, 64)
        symbols = maper["symbol"].tolist()

        if symbol_concurrency > 1:
            with ThreadPoolExecutor(max_workers=symbol_concurrency) as executor:
                day_results = list(
                    executor.map(
                        lambda symbol: run_symbol_task(
                            rag_agent, args, symbol, trading_day, sub_dataset, static_knowledge, date_dict
                        ),
                        symbols,
                    )
                )
            for result, retrieved_doc in day_results:
                result_df_list.append(result)
                doc_dict_list.append(retrieved_doc)
        else:
            for symbol in symbols:
                result, retrieved_doc = run_symbol_task(
                    rag_agent, args, symbol, trading_day, sub_dataset, static_knowledge, date_dict
                )
                result_df_list.append(result)
                doc_dict_list.append(retrieved_doc)

    rag_agent.log_time(args.runtime_recording_path)
    rag_agent.log_infer_time(args.runtime_recording_path)
    if args.backbone == "no model":
        print("no LLM specified, only store the retrieval results.")
    else:
        result_df = pd.concat(result_df_list, axis=0)
        result_df.to_csv(args.result_path, index=False, encoding="utf-8-sig")
    if not args.preload_doc_path:
        retrieve_df = pd.DataFrame(doc_dict_list)
        retrieve_df["symbol"] = retrieve_df["symbol"].map(normalize_symbol)
        retrieve_df.to_csv(args.doc_path, index=False, encoding="utf-8-sig")

    args_dict = {"parsed_args": vars(args)}
    with open(args.args_path, "a", encoding="utf-8") as f:
        json.dump(args_dict, f)
        f.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="STEPS + MATA experiments (CSI-100 / BGE-ZH).")
    parser.add_argument("--first_trading_day", default="2024-01-01")
    parser.add_argument("--last_trading_day", default="2025-12-31")
    parser.add_argument("--model_name", default="steps", choices=["steps"])
    parser.add_argument("--lookback", default=1)
    parser.add_argument("--backbone", default="vllm", help="vllm/llama3/llama3_70/gpt4o/no model")
    parser.add_argument("--vllm_base_url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--vllm_model", default="meta-llama-3-8b-instruct")
    parser.add_argument("--vllm_tokenizer_path", default=None)
    parser.add_argument("--vllm_max_tokens", default=1000, type=int)
    parser.add_argument("--vllm_temperature", default=0.1, type=float)
    parser.add_argument("--vllm_top_p", default=0.9, type=float)
    parser.add_argument("--vllm_timeout", default=600, type=int)
    parser.add_argument("--result_path", default=str(output_dir() / "csi100_steps_mata.csv"))
    parser.add_argument("--doc_path", default=str(output_dir() / "retrieval_result/csi100_steps_doc.csv"))
    parser.add_argument("--source_path", default=str(DATA / "news_llama3/csi100_summary.pkl"))
    parser.add_argument("--ts_path", default=str(DATA / "csi100_ts.pkl"))
    parser.add_argument("--summary_path", default=str(DATA / "csi100_business_summary.pkl"))
    parser.add_argument("--language", default="zh", choices=["zh", "en"])
    parser.add_argument("--runtime_recording_path", default=str(logs_dir() / "steps_run_time.log"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--topk", default=10)
    parser.add_argument("--style", default="mata", choices=["direct", "mata"],
                        help="mata = 9-aspect multi-agent reasoning; direct = single-shot LLM")
    parser.add_argument("--parallel_questions", default=9, type=int,
                        help="parallel workers for 9 MATA perspective questions")
    parser.add_argument("--symbol_concurrency", default=1, type=int)
    parser.add_argument("--preload_doc_path", default=False)
    return parser.parse_args()


if __name__ == "__main__":
    myargs = parse_args()
    kw = os.path.splitext(os.path.basename(myargs.result_path))[0]
    if "--doc_path" not in sys.argv:
        myargs.doc_path = str(output_dir() / "retrieval_result" / f"{kw}_doc.csv")
    myargs.runtime_recording_path = str(logs_dir() / f"{kw}.log")
    myargs.args_path = str(logs_dir() / f"{kw}.json")
    main(myargs)
