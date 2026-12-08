"""Text normalization and stop-word removal for data/splits/{train,val}.csv."""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
DEFAULT_OUT_DIR = ROOT / "results" / "preprocessed"
WORDCLOUD_DIR = ROOT / "data" / "wordcloud"
WORDCLOUD_EXPORTS = {
    "train.csv": "without_sl_train.csv",
    "val.csv": "without_sl_val.csv",
}

NEGATION_WORDS = frozenset({
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
})


def build_stop_words(keep_negations: bool = False) -> frozenset[str]:
    """Return the English stop-word set, optionally preserving negation words."""
    if keep_negations:
        return ENGLISH_STOP_WORDS - NEGATION_WORDS
    return ENGLISH_STOP_WORDS


def normalize_text(text: str) -> str:
    """Unicode-normalize, lowercase, strip punctuation, and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", text).lower()
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def remove_stop_words(text: str, stop_words: frozenset[str]) -> str:
    """Remove stop words from whitespace-separated normalized text."""
    if not text:
        return ""
    tokens = [tok for tok in text.split() if tok not in stop_words]
    return " ".join(tokens)


def preprocess_text(text: str, stop_words: frozenset[str]) -> str:
    """Normalize text and remove stop words."""
    return remove_stop_words(normalize_text(text), stop_words)


def upsert_csv(df: pd.DataFrame, out_path: Path, key_col: str = "id") -> int:
    """Upsert rows into out_path keyed by key_col so repeated runs never duplicate rows."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    incoming = df.drop_duplicates(subset=[key_col], keep="last")
    if out_path.exists():
        existing = pd.read_csv(out_path, encoding="utf-8-sig")
        if key_col in existing.columns:
            existing = existing[~existing[key_col].isin(incoming[key_col])]
            combined = pd.concat([existing, incoming], ignore_index=True)
            order = {k: i for i, k in enumerate(incoming[key_col])}
            combined["_ord"] = combined[key_col].map(lambda k: order.get(k, len(order)))
            combined = combined.sort_values("_ord", kind="stable").drop(columns=["_ord"])
        else:
            combined = incoming
    else:
        combined = incoming
    combined.to_csv(out_path, index=False, encoding="utf-8")
    return len(combined)


def process_split(
    in_path: Path,
    out_path: Path,
    stop_words: frozenset[str],
    wordcloud_path: Path | None = None,
) -> dict[str, int | float]:
    """Load a split CSV, preprocess its text column, and upsert to out_path and wordcloud_path."""
    df = pd.read_csv(in_path, encoding="utf-8-sig")
    if "text" not in df.columns:
        raise ValueError(f"Expected 'text' column in {in_path}")

    raw_text = df["text"].fillna("").astype(str)
    clean_text = raw_text.map(lambda s: preprocess_text(s, stop_words))

    out_df = df.copy()
    out_df["raw_text"] = raw_text
    out_df["text"] = clean_text

    rows_written = upsert_csv(out_df, out_path)
    if wordcloud_path is not None:
        upsert_csv(out_df, wordcloud_path)

    raw_tokens = raw_text.str.split().str.len().mean()
    clean_tokens = clean_text.str.split().str.len().mean()
    empty_after = int((clean_text == "").sum())
    return {
        "rows": rows_written,
        "empty_after": empty_after,
        "avg_tokens_before": round(float(raw_tokens), 2),
        "avg_tokens_after": round(float(clean_tokens), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize text and remove stop words on data/splits CSV files."
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=SPLITS_DIR,
        help="Directory containing train.csv and val.csv (default: data/splits).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for preprocessed CSVs (default: results/preprocessed).",
    )
    parser.add_argument(
        "--wordcloud-dir",
        type=Path,
        default=WORDCLOUD_DIR,
        help="Directory for without_sl_{train,val}.csv exports (default: data/wordcloud).",
    )
    parser.add_argument(
        "--keep-negations",
        action="store_true",
        help="Keep negation words (no, not, never, etc.) during stop-word removal.",
    )
    args = parser.parse_args()

    stop_words = build_stop_words(keep_negations=args.keep_negations)
    for split_name in ("train.csv", "val.csv"):
        in_path = args.splits_dir / split_name
        if not in_path.exists():
            raise FileNotFoundError(f"Missing split file: {in_path}")
        out_path = args.out_dir / split_name
        wc_path = args.wordcloud_dir / WORDCLOUD_EXPORTS[split_name]
        stats = process_split(in_path, out_path, stop_words, wordcloud_path=wc_path)
        print(
            f"{split_name}: {stats['rows']} rows -> {out_path.relative_to(ROOT)} & "
            f"{wc_path.relative_to(ROOT)} | "
            f"avg tokens {stats['avg_tokens_before']} -> {stats['avg_tokens_after']} | "
            f"empty after cleaning: {stats['empty_after']}"
        )


if __name__ == "__main__":
    main()
