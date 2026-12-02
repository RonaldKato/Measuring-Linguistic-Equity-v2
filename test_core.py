"""Fast unit tests: python -m pytest tests"""
import numpy as np
import pandas as pd
from equity_audit.data import fix_encoding, is_non_answer, list_export
from equity_audit.integrity import drift_offsets, _dp_align
from equity_audit.alignment import fit_map
from equity_audit.config import Config


def test_encoding_and_non_answers():
    assert fix_encoding("Ebiddi≈ã≈ãana") == "Ebiddiŋŋana"
    assert is_non_answer("Repeated") and is_non_answer("[No answer provided in the original record.]")
    assert is_non_answer(np.nan) and not is_non_answer("Yes, I lost the baby before giving birth.")


def test_dropped_blank_creates_drift():
    wide = pd.DataFrame({"row_id": range(4), "category": ["c"] * 4, "English": list("abcd"),
                         "Runyankore": ["A", np.nan, "C", "D"]})
    off = drift_offsets(list_export(wide, ["English", "Runyankore"]), "English", "Runyankore")["c"]
    assert off == [(0, 0), (1, 1), (2, 1)]


def test_dp_alignment_skips_gap():
    S = np.full((3, 4), -1.0); S[0, 0] = S[1, 2] = S[2, 3] = 1.0
    assert _dp_align(S, 0.02) == [(0, 0), (1, 2), (2, 3)]


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(0); X = rng.normal(size=(200, 8))
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert np.allclose(fit_map(X, X @ Q, "procrustes", Config()), Q, atol=1e-6)
