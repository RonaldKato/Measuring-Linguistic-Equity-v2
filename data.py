"""Load the row-aligned master sheet and build long-format corpora.

The master sheet has one row per item: Category, Question, and one answer column per language.
Each row is one parallel unit, so ``row_id`` is the pair identifier.
"""
import re
import pandas as pd

CATEGORY_NAMES = {
    "about healthcare access": "Healthcare access",
    "about medical history and lifestyle": "Medical history & lifestyle",
    "about mental health and support": "Mental-health support",
    "about recovery and baby care": "Recovery: baby care",
    "about recovery and health": "Recovery: own health",
    "about symptoms and concerns": "Symptoms & concerns",
    "about traditional and cultural practices": "Traditional practices",
    "community and cultural considerations": "Community & cultural",
}

# English cells that are not answers: placeholders, editorial notes, generated filler.
NON_ANSWER_PATTERNS = [
    r"^repeated\W*(\(\d+\))?\W*$",
    r"^\[no answer",
    r"answer was empty in the original",
    r"in the original data",
    r"not answered in the original response",
    r"i will provide a general",
    r"^\((this|note)\b",
]
_NON_ANSWER = re.compile("|".join(NON_ANSWER_PATTERNS), re.IGNORECASE)
_MOJI = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


def fix_encoding(s):
    """Undo UTF-8 text that was decoded as Mac Roman (e.g. 'Ebiddi≈ã≈ãana' -> 'Ebiddiŋŋana')."""
    if not isinstance(s, str):
        return s
    try:
        s = s.encode("mac_roman").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    for bad, good in _MOJI.items():
        s = s.replace(bad, good)
    return re.sub(r"\s+", " ", s).strip()


def is_non_answer(s):
    return (not isinstance(s, str)) or s.strip() == "" or bool(_NON_ANSWER.search(s))


def load_master(path, languages):
    """Return the cleaned wide table with columns row_id, category, question, <languages>, non_answer."""
    df = pd.read_excel(path) if str(path).lower().endswith((".xls", ".xlsx")) else pd.read_csv(path)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    df.columns = [str(c).strip() for c in df.columns]
    key = df["Category"].astype(str).str.lower().str.strip().str.rstrip(":").str.strip()
    df = df[key.isin(CATEGORY_NAMES)].copy()           # drops stray header rows
    df["category"] = key[key.isin(CATEGORY_NAMES)].map(CATEGORY_NAMES)
    df["question"] = df["Question"].map(fix_encoding)
    for lang in languages:
        df[lang] = df[lang].map(fix_encoding).where(lambda s: s.astype(str).str.len() > 0)
    df["non_answer"] = df["English"].map(is_non_answer)
    df = df.reset_index(drop=True)
    df["row_id"] = df.index
    return df[["row_id", "category", "question"] + languages + ["non_answer"]]


def _dedup(long):
    long = long.drop_duplicates(subset=["category", "language", "question", "answer"])
    return long.drop_duplicates(subset=["language", "pair_id"]).reset_index(drop=True)


def gold_long(wide, languages):
    """Row-aligned corpus: pair_id is the sheet row. Non-answers and blank cells are excluded."""
    rec = []
    for _, r in wide[~wide.non_answer].iterrows():
        for lang in languages:
            if isinstance(r[lang], str):
                rec.append((r.category, lang, r.row_id, r.question, r[lang], r.row_id))
    return _dedup(pd.DataFrame(rec, columns=["category", "language", "pair_id", "question", "answer", "true_row"]))


def list_export(wide, languages):
    """Per-language answer lists with blank cells dropped (how the earlier release was built).

    Returns {category: {language: [(true_row, answer), ...]}} in sheet order.
    """
    out = {}
    for cat, g in wide.groupby("category", sort=False):
        out[cat] = {lang: [(r, a) for r, a in zip(g.row_id, g[lang]) if isinstance(a, str)] for lang in languages}
    return out


def positional_long(wide, lists, languages, mapping=None):
    """Pair items by list position against the pivot list (the 'as released' corpus).

    If ``mapping`` is given ({category: {target_index: bridge_index}}) for the repair target,
    those items are re-indexed through the bridge list instead.
    """
    non_answer = set(wide.row_id[wide.non_answer])
    qs = dict(zip(wide.row_id, wide.question))
    rec = []
    for cat, by_lang in lists.items():
        pivot_rows = [r for r, _ in by_lang[languages[0]]]
        for lang in languages:
            items = by_lang[lang]
            if mapping is not None and lang in mapping:
                pairs = [(k, mapping[lang][cat][k]) for k in sorted(mapping[lang][cat])]
                bridge_rows = mapping[lang]["_bridge_rows"][cat]
                assigned = [(k, bridge_rows[j]) for k, j in pairs]
            else:
                assigned = [(k, pivot_rows[k]) for k in range(min(len(items), len(pivot_rows)))]
            for k, pid in assigned:
                if pid in non_answer:
                    continue
                true_row, ans = items[k]
                rec.append((cat, lang, pid, qs[pid], ans, true_row))
    return _dedup(pd.DataFrame(rec, columns=["category", "language", "pair_id", "question", "answer", "true_row"]))
