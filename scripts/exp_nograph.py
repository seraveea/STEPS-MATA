import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pandas as pd
from datasets import Dataset
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.noGraph_RAG import normalize_symbol, vanilla_RAG
from models.FinGPT import FinGPT_forecaster
from datasets.utils.logging import disable_progress_bar
from UAE_embedding import UAE_embeder
from utils import get_trading_days, x_month_ago, BGE_embeder, pd_format_date
from utils import fingpt_instance, llama3_70_instance, vllm_instance, ll3_instance
from paths_config import data_dir

DATA = data_dir()

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ["DISABLE_TQDM"] = "1"
disable_progress_bar()

def enable_symbol_parallel(rag_agent):
    rag_agent._stats_lock = threading.Lock()
    rag_agent._embed_lock = threading.Lock()


def run_symbol_task(rag_agent, args, symbol, trading_day, sub_dataset, reply_lock=None):
    ctx = reply_lock if reply_lock is not None else nullcontext()
    with ctx:
        if args.model_name == "RAG":
            return rag_agent.rag_reply(symbol, trading_day, sub_dataset, int(args.topk))
        if args.model_name == "GCS":
            return rag_agent.gcs_reply(symbol, trading_day, sub_dataset, int(args.topk))
        raise ValueError(
            f"official_src baselines only support RAG (Semantic Retrieval) or GCS (Web Search); "
            f"got model_name={args.model_name!r}"
        )


def main(args):
    dataset_df = pd.read_pickle(args.source_path)
    dataset_df = dataset_df.copy()
    dataset_df['published time'] = dataset_df['published time'].apply(pd_format_date)
    dataset_df['symbol'] = dataset_df['symbol'].apply(lambda x: x.strip("'"))
    trading_days_cal = get_trading_days(args.first_trading_day, args.last_trading_day, args.language)
    result_df_list = []
    doc_dict_list = []
    if args.backbone in ('llama3', 'vllm'):
        llm = vllm_instance(args) if args.backbone == 'vllm' else ll3_instance(args)
    elif args.backbone == 'fingpt':
        llm = fingpt_instance(args).eval()
    elif args.backbone == 'gpt4o':
        llm = args.backbone
    elif args.backbone == 'llama3_70':
        llm = llama3_70_instance(args)
    else:
        llm = 'no model'
    # Embedder is only needed for on-the-fly retrieval. With --preload_doc_path the
    # docs are resolved from the saved URL list, so skip loading UAE/BGE entirely
    # (no model weights, no GPU memory, no vectorization).
    if args.preload_doc_path:
        embeder = None
    elif args.language == 'zh':
        embeder = BGE_embeder(args.device)
    elif args.backbone == 'no model' and args.model_name == 'GCS':
        embeder = None
    else:
        embeder = UAE_embeder(args.device)

    if args.language == 'zh':
        maper = pd.read_csv(DATA / "index_csi100.csv")
    else:
        maper = pd.read_csv(DATA / "index_nasdaq.csv")
    maper['symbol'] = maper['symbol'].str.strip("'")
    ts = pd.read_pickle(args.ts_path)
    summary = pd.read_pickle(args.summary_path)
    if args.backbone == 'fingpt':
        rag_agent = FinGPT_forecaster(
            llm, ts, summary, maper, embeder, args.preload_doc_path,
            style=args.style, language=args.language,
            max_tokens=int(args.vllm_max_tokens),
        )
    else:
        rag_agent = vanilla_RAG(
            llm, ts, summary, maper, embeder, args.preload_doc_path,
            style=args.style, language=args.language, max_tokens=args.vllm_max_tokens,
        )

    symbol_concurrency = max(1, int(args.symbol_concurrency))
    if symbol_concurrency > 1:
        enable_symbol_parallel(rag_agent)
        print(f"[INFO] symbol_concurrency={symbol_concurrency}")
    # The lock only exists to serialize access to the shared per-day FAISS index,
    # which is built/queried ONLY in non-preload RAG. In preload mode rag_reply
    # never touches FAISS, so holding this lock around the whole task (incl. the
    # LLM HTTP call) would needlessly serialize all symbols -> vLLM sees ~1 req
    # at a time and the GPU sits idle. Disable it when preloading.
    rag_faiss_lock = (
        threading.Lock()
        if symbol_concurrency > 1 and args.model_name == "RAG" and not args.preload_doc_path
        else None
    )

    for trading_day in tqdm(trading_days_cal):
        start_day = x_month_ago(trading_day, int(args.lookback))
        mask = (
            (dataset_df['published time'] < trading_day)
            & (dataset_df['published time'] > start_day)
        )
        sub_df = dataset_df.loc[mask].reset_index(drop=True)
        if args.model_name == 'GCS' or (args.model_name == 'RAG' and args.preload_doc_path):
            # preload RAG resolves docs via a vectorized url isin() over this
            # DataFrame, so keep it as pandas (no faiss / HF Dataset needed).
            day_pool = sub_df
        elif args.model_name == 'RAG' and not args.preload_doc_path:
            day_pool = Dataset.from_pandas(sub_df, split='train')
            day_pool = day_pool.add_faiss_index(column='embedding')
        else:
            day_pool = Dataset.from_pandas(sub_df, split='train')
        symbols = maper['symbol'].tolist()
        if symbol_concurrency > 1:
            with ThreadPoolExecutor(max_workers=symbol_concurrency) as executor:
                day_results = list(
                    executor.map(
                        lambda symbol: run_symbol_task(
                            rag_agent, args, symbol, trading_day, day_pool, rag_faiss_lock
                        ),
                        symbols,
                    )
                )
            for result, retrieved_doc in day_results:
                result_df_list.append(result)
                doc_dict_list.append(retrieved_doc)
        else:
            for symbol in tqdm(symbols, leave=False):
                result, retrieved_doc = run_symbol_task(
                    rag_agent, args, symbol, trading_day, day_pool, rag_faiss_lock
                )
                result_df_list.append(result)
                doc_dict_list.append(retrieved_doc)
    rag_agent.log_time(args.runtime_recording_path)
    rag_agent.log_infer_time(args.runtime_recording_path)
    if args.backbone == 'no model':
        print('no LLM specified, only store the retrieval results.')
    else:
        result_df = pd.concat(result_df_list, axis=0)
        result_df.to_csv(args.result_path, index=False, encoding='utf-8-sig')
    if not args.preload_doc_path:
        retrieve_df = pd.DataFrame(doc_dict_list)
        retrieve_df['symbol'] = retrieve_df['symbol'].map(normalize_symbol)
        retrieve_df.to_csv(args.doc_path, index=False, encoding='utf-8-sig')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first_trading_day', default='2024-01-01')
    parser.add_argument('--last_trading_day', default='2024-07-01')
    parser.add_argument('--model_name', default='GCS',
                        choices=['RAG', 'GCS'],
                        help='GCS=Web Search baseline; RAG=Semantic Retrieval baseline')
    parser.add_argument('--lookback', default=1)
    parser.add_argument('--backbone', default='vllm',
                        help='vllm/llama3/fingpt/gpt4o/llama3_70/no model')
    parser.add_argument('--vllm_base_url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--vllm_model', default='meta-llama-3-8b-instruct')
    parser.add_argument('--vllm_tokenizer_path', default=None)
    parser.add_argument('--vllm_max_tokens', default=512, type=int)
    parser.add_argument('--vllm_temperature', default=0.1, type=float)
    parser.add_argument('--vllm_top_p', default=0.9, type=float)
    parser.add_argument('--vllm_timeout', default=600, type=int)
    parser.add_argument('--result_path', default='output/nograph_summary_GCS_Q1.csv',
                        help='the path of saving llm reply result')
    parser.add_argument('--doc_path', default='output/retrieval_only/nograph_summary_GCS_doc_Q1.csv',
                        help='the path of saving retrieved file list')
    parser.add_argument('--source_path', default='data/new_llama3/nasdaq_summary24.pkl',
                        help='doc pool; for language=en use UAE-embedded pkl e.g. nasdaq_summary24_UAEembedding.pkl')
    parser.add_argument('--ts_path', default='data/nasdaq_ts_2024.pkl')
    parser.add_argument('--summary_path', default='data/ndx100_business_summary.pkl',
                        help='the path of static knowledge')
    parser.add_argument('--language', default='zh', choices=['zh', 'en'])
    parser.add_argument('--runtime_recording_path', default='logs/gcs_run_time.log')
    parser.add_argument('--device', default="cuda:0")
    parser.add_argument('--topk', default=10)
    parser.add_argument('--style', default='direct', choices=['direct', 'mata'],
                        help='direct = LLM end-to-end prediction (baselines)')
    parser.add_argument('--preload_doc_path', default=False)
    parser.add_argument('--symbol_concurrency', default=1, type=int,
                        help='parallel workers for symbols within each trading day')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    myargs = parse_args()
    kw = os.path.splitext(os.path.basename(myargs.result_path))[0]
    if '--doc_path' not in sys.argv:
        myargs.doc_path = 'output/retrieval_result/' + kw + '_doc.csv'
    myargs.runtime_recording_path = 'logs/' + kw + '.log'
    myargs.args_path = 'logs/' + kw + '.json'
    main(myargs)
