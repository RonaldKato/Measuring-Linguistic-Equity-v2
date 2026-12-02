"""equity_audit: a pretraining-free linguistic-equity audit for parallel multilingual corpora.

Pipeline (see README):
  1. data       load the row-aligned master sheet, repair encodings, flag non-answers
  2. integrity  check parallelism; detect and repair index drift with a bridge language
  3. features   per-language character n-gram TF-IDF -> truncated SVD
  4. alignment  map each language into the pivot space (Procrustes, CL-SPA); retrieval metrics
  5. equity     Linguistic Equity Score (LES) with bootstrap intervals
  6. transfer   in-language classifiers and leakage-free zero-shot transfer
  7. topics     NMF topic profiles and the category network (diagnostic)
  8. report     results.json, numbers.tex, figures
"""
__version__ = "2.0.0"
