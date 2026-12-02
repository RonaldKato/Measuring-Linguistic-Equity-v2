"""End-to-end audit: runs every stage for the gold, as-released and repaired corpora."""
import json
import time
from pathlib import Path
from . import data, integrity, features, alignment, equity, transfer, topics, stats, figures
from .config import Config


def run(data_path, out_dir, cfg=None, make_figures=True, log=print):
    cfg = cfg or Config()
    out = Path(out_dir); (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    L = cfg.languages

    log("1/8 loading master sheet")
    wide = data.load_master(data_path, L)
    lists = data.list_export(wide, L)

    log("2/8 integrity check and blind repair")
    sheet = integrity.sheet_report(wide, L)
    offsets = integrity.drift_offsets(lists, cfg.pivot, cfg.repair_target)
    n_off = sum(len(v) for v in offsets.values())
    misplaced = sum(o != 0 for v in offsets.values() for _, o in v)
    mapping = integrity.bridge_repair(lists, cfg.repair_target, cfg.bridge, cfg.repair_ngram, cfg.repair_gap, cfg.repair_quantile)
    rep_acc = integrity.repair_accuracy(lists, mapping, cfg.repair_target)

    corpora = {"gold": data.gold_long(wide, L),
               "released": data.positional_long(wide, lists, L),
               "repaired": data.positional_long(wide, lists, L, mapping={cfg.repair_target: mapping})}
    comp = equity.completeness(wide, L)

    res = {"config": cfg.__dict__, "sheet": sheet, "completeness": comp,
           "drift": {"items": n_off, "misplaced": misplaced, "max_offset": max(abs(o) for v in offsets.values() for _, o in v)},
           "repair": rep_acc, "conditions": {}}
    for name, long in corpora.items():
        log(f"3-6/8 condition '{name}': features, alignment, LES, transfer")
        sp = features.language_spaces(long, cfg)
        al = alignment.run_alignment(sp, cfg)
        r = {"rows": int(len(long)), "per_language": long.language.value_counts().to_dict(),
             "pair_correct": float((long.pair_id == long.true_row).mean()),
             "pair_correct_rn": float((lambda d: (d.pair_id == d.true_row).mean())(long[long.language == cfg.repair_target])),
             "align": al, "les": equity.les(sp, al, comp, cfg), "transfer": transfer.zero_shot(sp, cfg)}
        if name in ("gold", "released"):
            r["budget"] = alignment.budget_curve(sp, cfg)
        if name == "gold":
            r["topic_fidelity"] = alignment.topic_fidelity(sp, cfg)
            r["topic_effects"] = stats.topic_effects(long, sp, cfg)
            r["corruption"] = {m: alignment.corruption_curve(sp, cfg, mode=m) for m in ("shift", "random")}
        res["conditions"][name] = r

    log("7/8 topics, in-language models, richness tests (gold)")
    gold = corpora["gold"]
    res["topics"] = topics.topic_network(gold, cfg)
    res["in_language"] = transfer.in_language(gold, cfg)
    res["richness_tests"] = stats.richness_tests(gold, L)
    res["seconds"] = time.time() - t0

    log("8/8 writing results and figures")
    json.dump(res, open(out / "results.json", "w"), indent=1, default=float)
    write_numbers(res, out / "numbers.tex")
    if make_figures:
        f = out / "figures"
        g, rl = res["conditions"]["gold"], res["conditions"]["released"]
        figures.corpus_profile(gold, L, f)
        figures.drift(offsets, f)
        figures.les(g["les"], rl["les"], f)
        figures.budget(g["budget"], rl["budget"], f)
        figures.transfer(g["transfer"], rl["transfer"], f)
        figures.clspa(g["align"], rl["align"], f)
        figures.topics(res["topics"], f)
        figures.in_language(res["in_language"], f)
    log(f"done in {time.time() - t0:.0f}s -> {out}")
    return res


def write_numbers(res, path):
    """LaTeX macros so that every number in the paper comes straight from results.json."""
    g, rl, rp = (res["conditions"][k] for k in ("gold", "released", "repaired"))
    def f3(x): return f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.3f}"
    def f2(x): return f"{x:.2f}"
    def pct(x): return f"{100 * x:.0f}\\%"
    m = {
        "nRows": f"{res['sheet']['rows']:,}", "nNonAnswer": res["sheet"]["non_answer_rows"],
        "nBlankRN": res["sheet"]["blank_cells"]["Runyankore"], "nGoldItems": f"{g['rows']:,}",
        "driftItems": f"{res['drift']['items']:,}", "driftMisplaced": f"{res['drift']['misplaced']:,}",
        "driftPct": pct(res["drift"]["misplaced"] / res["drift"]["items"]), "driftMax": res["drift"]["max_offset"],
        "repMatched": f"{res['repair']['matched']:,}", "repCorrect": f"{res['repair']['correct']:,}",
        "repAcc": pct(res["repair"]["accuracy"]), "repCoverage": pct(res["repair"]["coverage"]),
        "releasedPairCorrectRN": pct(_lang_pair_correct(res, "released")),
        "seconds": f"{res['seconds'] / 60:.0f}",
    }
    for cond, r in (("Gold", g), ("Rel", rl), ("Rep", rp)):
        for lang, ab in (("SW", "Swahili"), ("LG", "Luganda"), ("RN", "Runyankore")):
            for meth, mab in (("procrustes", "Pro"), ("clspa", "Cls"), ("none", "None")):
                a = r["align"][ab][meth]
                m[f"p{cond}{lang}{mab}"] = f3(a["p1"]); m[f"pf{cond}{lang}{mab}"] = f3(a["p5"]); m[f"mrr{cond}{lang}{mab}"] = f3(a["mrr"])
            t = r["transfer"][ab]
            m[f"zs{cond}{lang}"] = f3(t["zs_acc"]); m[f"en{cond}{lang}"] = f3(t["en_acc"])
            m[f"gap{cond}{lang}"] = f"{100 * t['gap']:.1f}"; m[f"gapsd{cond}{lang}"] = f"{100 * t['gap_sd']:.1f}"
        for lang, ab in (("EN", "English"), ("SW", "Swahili"), ("LG", "Luganda"), ("RN", "Runyankore")):
            e = r["les"][ab]
            m[f"les{cond}{lang}"] = f2(e["LES"]); m[f"C{cond}{lang}"] = f3(e["C"]); m[f"rho{cond}{lang}"] = f2(e["rho"])
    with open(path, "w") as fh:
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def _lang_pair_correct(res, cond):
    return res["conditions"][cond].get("pair_correct_rn", res["conditions"][cond]["pair_correct"])


def run_parallel(wide, cfg, name, out_dir, log=print):
    """Gold-only audit of an already row-aligned corpus (e.g. TICO-19): fidelity, LES, transfer, topics."""
    t0 = time.time()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    long = data.gold_long(wide, cfg.languages)
    sp = features.language_spaces(long, cfg)
    al = alignment.run_alignment(sp, cfg)
    res = {"corpus": name, "languages": cfg.languages, "rows": int(len(wide)),
           "per_language": long.language.value_counts().to_dict(),
           "topics": long[long.language == cfg.pivot].category.value_counts().to_dict(),
           "align": al, "les": equity.les(sp, al, equity.completeness(wide, cfg.languages), cfg),
           "transfer": transfer.zero_shot(sp, cfg), "topic_fidelity": alignment.topic_fidelity(sp, cfg),
           "topic_effects": stats.topic_effects(long, sp, cfg),
           "corruption": {m: alignment.corruption_curve(sp, cfg, mode=m) for m in ("shift", "random")},
           "richness_tests": stats.richness_tests(long, cfg.languages)}
    res["seconds"] = time.time() - t0
    json.dump(res, open(out / f"results_{name}.json", "w"), indent=1, default=float)
    log(f"{name}: done in {res['seconds']:.0f}s")
    return res


def write_parallel_numbers(res, path, prefix="tico"):
    """LaTeX macros for a run_parallel result, e.g. \\ticoPoneHA, \\ticoLesZU, \\ticoGapFR."""
    ab = {"Swahili": "SW", "Luganda": "LG", "Hausa": "HA", "Zulu": "ZU", "French": "FR", "Amharic": "AM",
          "Arabic": "AR", "Hindi": "HI", "English": "EN"}
    def f3(x): return f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.3f}"
    m = {f"{prefix}Rows": f"{res['rows']:,}"}
    for lang, a in res["align"].items():
        k = ab[lang]
        m[f"{prefix}Pone{k}"] = f3(a["procrustes"]["p1"]); m[f"{prefix}PoneSd{k}"] = f3(a["procrustes"]["p1_sd"])
        m[f"{prefix}Pfive{k}"] = f3(a["procrustes"]["p5"]); m[f"{prefix}Mrr{k}"] = f3(a["procrustes"]["mrr"])
        m[f"{prefix}Cls{k}"] = f3(a["clspa"]["p1"]); m[f"{prefix}Strict{k}"] = f3(a["procrustes"]["p1_strict"])
        t = res["transfer"][lang]
        m[f"{prefix}Gap{k}"] = f"{100 * t['gap']:.1f}"; m[f"{prefix}Zs{k}"] = f3(t["zs_acc"])
    for lang, e in res["les"].items():
        m[f"{prefix}Les{ab[lang]}"] = f"{e['LES']:.2f}"; m[f"{prefix}Rho{ab[lang]}"] = f"{e['rho']:.2f}"
    with open(path, "w") as fh:
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
