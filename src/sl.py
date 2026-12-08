"""Word lemmatization and stemming on data/wordcloud/without_sl_{train,val}.csv."""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline_1 import ROOT, WORDCLOUD_DIR, upsert_csv  # noqa: E402

SL_PAIRS = (
    ("without_sl_train.csv", "with_sl_train.csv"),
    ("without_sl_val.csv", "with_sl_val.csv"),
)

IRREGULAR_LEMMAS = {
    "am": "be", "is": "be", "are": "be", "was": "be", "were": "be", "been": "be",
    "has": "have", "had": "have", "having": "have",
    "does": "do", "did": "do", "done": "do",
    "went": "go", "gone": "go", "goes": "go",
    "got": "get", "gotten": "get",
    "made": "make", "paid": "pay", "sent": "send", "spent": "spend",
    "lost": "lose", "stolen": "steal", "stole": "steal",
    "frozen": "freeze", "froze": "freeze", "broken": "break", "broke": "break",
    "taken": "take", "took": "take", "given": "give", "gave": "give",
    "seen": "see", "saw": "see", "told": "tell", "found": "find",
    "bought": "buy", "brought": "bring", "kept": "keep", "left": "leave",
    "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
    "children": "child", "men": "man", "women": "woman", "people": "person",
    "fees": "fee", "cards": "card", "charges": "charge",
}

_VOWELS = frozenset("aeiou")


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(word: str) -> int:
    """Count VC sequences (Porter stemmer measure m)."""
    forms = ["c" if _is_consonant(word, i) else "v" for i in range(len(word))]
    collapsed = "".join(ch for i, ch in enumerate(forms) if i == 0 or ch != forms[i - 1])
    return collapsed.count("vc")


def _has_vowel(word: str) -> bool:
    return any(not _is_consonant(word, i) for i in range(len(word)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    return (
        len(word) >= 3
        and _is_consonant(word, len(word) - 1)
        and not _is_consonant(word, len(word) - 2)
        and _is_consonant(word, len(word) - 3)
        and word[-1] not in "wxy"
    )


def _replace_suffix(word: str, suffix: str, replacement: str, min_m: int = 0) -> tuple[str, bool]:
    if word.endswith(suffix):
        stem = word[: -len(suffix)]
        if _measure(stem) > min_m:
            return stem + replacement, True
        return word, True
    return word, False


def lemmatize_token(token: str) -> str:
    """Apply lightweight English lemmatization before stemming."""
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ves") and len(token) > 4:
        return token[:-3] + "f"
    if re.search(r"(s|x|z|ch|sh)es$", token):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    return token


def stem_token(word: str) -> str:
    """Porter Stemmer (1980) for a lowercase alphabetic/alphanumeric token."""
    if len(word) <= 2 or not word.isalpha():
        return word

    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif not word.endswith("ss") and word.endswith("s"):
        word = word[:-1]

    # Step 1b
    step1b_extra = False
    if word.endswith("eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            word = word[:-1]
    elif word.endswith("ed") and _has_vowel(word[:-2]):
        word = word[:-2]
        step1b_extra = True
    elif word.endswith("ing") and _has_vowel(word[:-3]):
        word = word[:-3]
        step1b_extra = True

    if step1b_extra:
        if word.endswith(("at", "bl", "iz")):
            word += "e"
        elif _ends_double_consonant(word) and word[-1] not in "lsz":
            word = word[:-1]
        elif _measure(word) == 1 and _ends_cvc(word):
            word += "e"

    # Step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"

    # Step 2
    for suf, rep in (
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
        ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
        ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
    ):
        word, matched = _replace_suffix(word, suf, rep, min_m=0)
        if matched:
            break

    # Step 3
    for suf, rep in (
        ("icate", "ic"), ("ative", ""), ("alize", "al"),
        ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
    ):
        word, matched = _replace_suffix(word, suf, rep, min_m=0)
        if matched:
            break

    # Step 4
    for suf in (
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
        "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    ):
        if word.endswith(suf):
            stem = word[: -len(suf)]
            if _measure(stem) > 1:
                word = stem
            break
    else:
        if word.endswith("ion") and len(word) > 3 and word[-4] in "st":
            stem = word[:-3]
            if _measure(stem) > 1:
                word = stem

    # Step 5a & 5b
    if word.endswith("e"):
        stem = word[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _ends_cvc(stem)):
            word = stem
    if _measure(word) > 1 and _ends_double_consonant(word) and word.endswith("l"):
        word = word[:-1]

    return word


def stem_and_lemmatize(text: str) -> str:
    """Lemmatize and stem every whitespace-separated token in text."""
    if not isinstance(text, str) or not text.strip():
        return ""
    tokens = [stem_token(lemmatize_token(tok)) for tok in text.split()]
    return " ".join(tokens)


def process_wordcloud_file(in_path: Path, out_path: Path) -> dict[str, int | float]:
    """Read a without_sl CSV, apply lemmatization + stemming, and upsert to out_path."""
    df = pd.read_csv(in_path, encoding="utf-8-sig")
    if "text" not in df.columns:
        raise ValueError(f"Expected 'text' column in {in_path}")

    before_text = df["text"].fillna("").astype(str)
    after_text = before_text.map(stem_and_lemmatize)

    out_df = df.copy()
    out_df["text"] = after_text
    rows_written = upsert_csv(out_df, out_path)

    return {
        "rows": rows_written,
        "avg_tokens": round(float(after_text.str.split().str.len().mean()), 2),
        "unique_vocab_before": len({tok for s in before_text for tok in s.split()}),
        "unique_vocab_after": len({tok for s in after_text for tok in s.split()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stem and lemmatize data/wordcloud/without_sl_{train,val}.csv."
    )
    parser.add_argument(
        "--wordcloud-dir",
        type=Path,
        default=WORDCLOUD_DIR,
        help="Directory containing without_sl_* CSVs and receiving with_sl_* CSVs.",
    )
    args = parser.parse_args()

    for in_name, out_name in SL_PAIRS:
        in_path = args.wordcloud_dir / in_name
        if not in_path.exists():
            raise FileNotFoundError(
                f"Missing {in_path}. Run src/baseline_1.py first to generate it."
            )
        out_path = args.wordcloud_dir / out_name
        stats = process_wordcloud_file(in_path, out_path)
        print(
            f"{in_name} -> {out_path.relative_to(ROOT)}: {stats['rows']} rows | "
            f"avg tokens: {stats['avg_tokens']} | "
            f"unique vocab: {stats['unique_vocab_before']} -> {stats['unique_vocab_after']}"
        )


if __name__ == "__main__":
    main()
