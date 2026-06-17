"""Embed Chinese financial news with BGE-Large-ZH-v1.5 (paper encoder for CSI-100)."""

from __future__ import annotations

import argparse

import pandas as pd
from tqdm import tqdm

from utils import BGE_embeder

tqdm.pandas()


def embed_dataframe(df: pd.DataFrame, embeder: BGE_embeder, text_col: str = "one_sentence") -> pd.DataFrame:
    if text_col not in df.columns:
        raise KeyError(f"column '{text_col}' not in dataframe; available: {list(df.columns)}")
    out = df.copy()
    out["embedding"] = out[text_col].progress_apply(lambda x: embeder.embed(x))
    return out


def main(args: argparse.Namespace) -> None:
    df = pd.read_pickle(args.doc_path)
    embeder = BGE_embeder(args.device)
    df = embed_dataframe(df, embeder, text_col=args.text_col)
    df.to_pickle(args.result_path)
    sample = df["embedding"].iloc[0]
    print(f"[chinese_embedding] saved {len(df)} rows -> {args.result_path} (dim={len(sample)})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BGE-Large-ZH-v1.5 embedding for Chinese news pools.")
    parser.add_argument("--doc_path", required=True, help="Input pickle")
    parser.add_argument("--result_path", required=True, help="Output pickle with embeddings")
    parser.add_argument("--text_col", default="one_sentence")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
