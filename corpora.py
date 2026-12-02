"""Loaders for additional multi-way parallel corpora, returned in the same wide format as data.load_master.

TICO-19 (Anastasopoulos et al., 2020; CC0): COVID-19 health text, English source translated into many
languages, aligned by ``stringID``. Each sentence keeps its source document URL, which we map to one of
seven topics defined by the communicative purpose of the text.
"""
import csv
import glob
import os
import pandas as pd
from .data import fix_encoding

TICO_CODES = {"Swahili": "sw", "Luganda": "lg", "Hausa": "ha", "Zulu": "zu", "French": "fr", "Amharic": "am",
              "Arabic": "ar", "Hindi": "hi", "Kinyarwanda": "rw", "Somali": "so", "Oromo": "om", "Lingala": "ln"}

# Document -> topic. Ordered rules; the first matching key wins.
TICO_TOPICS = [
    ("1600_medical_domain_sentences", "Clinical care & pregnancy"),
    ("COVID-19_in_pregnancy", "Clinical care & pregnancy"),
    ("ncbi.nlm.nih.gov/pmc", "Biomedical research"),
    ("wiki/Coronavirus", "Biomedical research"),
    ("Angiotensin-converting_enzyme_2", "Biomedical research"),
    ("Bat_SARS-like", "Biomedical research"),
    ("Hand_washing", "Prevention & hygiene"),
    ("Workplace_hazard_controls", "Prevention & hygiene"),
    ("COVID-19_testing", "Testing, treatment & vaccines"),
    ("COVID-19_drug", "Testing, treatment & vaccines"),
    ("COVID-19_vaccine", "Testing, treatment & vaccines"),
    ("wikivoyage.org", "Public advice & policy"),
    ("Lightening_the_load", "Public advice & policy"),
    ("California_Executive_Order", "Public advice & policy"),
    ("Impact_of_the", "Society, education & news"),
    ("wikinews.org", "Society, education & news"),
    ("COVID-19_apps", "Society, education & news"),
    ("coronavirus_pandemic", "Disease & pandemic overview"),
    ("Coronavirus_disease_2019", "Disease & pandemic overview"),
    ("COVID-19_surveillance", "Disease & pandemic overview"),
]


def tico_topic(url):
    for key, topic in TICO_TOPICS:
        if key in url:
            return topic
    raise ValueError(f"unmapped TICO-19 document: {url}")


def load_tico(root, languages):
    """root: the unzipped ``tico19-testset`` folder (dev + test are combined: 3,071 sentences)."""
    rows = {}
    for lang in languages:
        if lang == "English":
            continue
        code = TICO_CODES[lang]
        files = glob.glob(os.path.join(root, "*", f"*.en-{code}.tsv"))
        if not files:
            raise FileNotFoundError(f"no TICO-19 file for {lang} ({code}) under {root}")
        for f in files:
            d = pd.read_csv(f, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
            for r in d.itertuples():
                rec = rows.setdefault(r.stringID, {"sid": r.stringID, "url": r.url, "English": fix_encoding(r.sourceString)})
                rec[lang] = fix_encoding(r.targetString) or None
    wide = pd.DataFrame(list(rows.values())).sort_values("sid").reset_index(drop=True)
    wide["category"] = wide.url.map(tico_topic)
    wide["question"] = wide.url          # document identifier, used only for de-duplication
    wide["non_answer"] = False
    wide["row_id"] = wide.index
    return wide[["row_id", "category", "question"] + languages + ["non_answer"]]
