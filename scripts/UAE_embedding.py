import os
import random
from pathlib import Path

import pandas as pd
import torch
from angle_emb import AnglE
from tqdm import tqdm

from paths_config import hf_cache, model_path

tqdm.pandas()


def resolve_uae_model_path() -> str:
    env = os.environ.get("UAE_MODEL_PATH")
    if env:
        return str(Path(env).resolve())
    mp = model_path("uae_large_v1")
    if mp.is_dir() and (mp / "config.json").exists():
        return str(mp.resolve())
    raise FileNotFoundError(
        "UAE-Large-V1 not found. Set UAE_MODEL_PATH or place weights under "
        "cache/huggingface/UAE-Large-V1 (see config/paths.json)."
    )


class UAE_embeder:
    def __init__(self, device="cpu"):
        random_seed = 42
        random.seed(random_seed)

        model_path_str = resolve_uae_model_path()
        huggingface_cache_path = str(hf_cache())
        os.environ["HF_HOME"] = huggingface_cache_path
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[UAE_embeder] model_path={model_path_str} device={self.device}")
        self.model = AnglE.from_pretrained(
            model_path_str,
            pooling_strategy="cls",
            cache_dir=huggingface_cache_path,
            model_kwargs={"local_files_only": True},
        ).to(self.device)

    def embed(self, sentence) -> object:
        with torch.no_grad():
            return self.model.encode([sentence])[0]


def embed_dataframe(df: pd.DataFrame, embeder: UAE_embeder, text_col: str = "one_sentence") -> pd.DataFrame:
    if text_col not in df.columns:
        raise KeyError(f"column '{text_col}' not in dataframe; available: {list(df.columns)}")
    out = df.copy()
    out["embedding"] = out[text_col].progress_apply(lambda x: embeder.embed(x))
    return out


def main(myargs):
    target_df = pd.read_pickle(myargs.doc_path)
    embeder = UAE_embeder(myargs.device)
    target_df = embed_dataframe(target_df, embeder, text_col=myargs.text_col)
    target_df.to_pickle(myargs.result_path)
    sample = target_df["embedding"].iloc[0]
    print(f"[UAE_embedding] saved {len(target_df)} rows -> {myargs.result_path} (dim={len(sample)})")


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Embed text with UAE-Large-V1 (English) and save pickle."
    )
    parser.add_argument("--doc_path", required=True, help="Input pickle (must contain text column)")
    parser.add_argument("--result_path", required=True, help="Output pickle with UAE embeddings")
    parser.add_argument("--text_col", default="one_sentence", help="Column to embed")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
