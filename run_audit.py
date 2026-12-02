#!/usr/bin/env python3
"""Run the full linguistic-equity audit.

    python run_audit.py --data Maternal_Multlingual_Dataset_Uganda_2026.xls --out outputs \\
                        --tico tico19-testset --tico-langs Swahili Luganda Hausa Zulu French Amharic
"""
import argparse, json
from pathlib import Path
from equity_audit.config import Config
from equity_audit.pipeline import run, run_parallel, write_parallel_numbers
from equity_audit import corpora, figures

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="row-aligned master sheet (.xls, .xlsx or .csv)")
    ap.add_argument("--out", default="outputs", help="output directory")
    ap.add_argument("--seeds", type=int, default=5, help="number of random splits")
    ap.add_argument("--tico", help="optional: unzipped TICO-19 tico19-testset folder")
    ap.add_argument("--tico-langs", nargs="+", default=["Swahili", "Luganda", "Hausa", "Zulu", "French", "Amharic"])
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    res = run(a.data, a.out, Config(seeds=seeds), make_figures=not a.no_figures)
    if a.tico:
        langs = ["English"] + a.tico_langs
        cfg = Config(languages=langs, seeds=seeds)
        tico = run_parallel(corpora.load_tico(a.tico, langs), cfg, "tico19", a.out)
        write_parallel_numbers(tico, Path(a.out) / "numbers_tico.tex")
        if not a.no_figures:
            g = res["conditions"]["gold"]
            figures.topic_heatmaps([("(a) Dialogues of Delivery: maternal answers", g["topic_fidelity"], g["topic_effects"]),
                                    ("(b) TICO-19: COVID-19 health text", tico["topic_fidelity"], tico["topic_effects"])],
                                   Path(a.out) / "figures")
            figures.corruption_and_budget(g["corruption"]["shift"], tico["corruption"]["shift"], g["budget"], Path(a.out) / "figures")
