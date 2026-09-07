"""Adjective-link quality on the annotated texts in tests/gold/ must not regress.

Run `.venv/bin/python evaluate.py` to see the per-file scores and the missed or
spurious links; `--update-baseline` records a deliberately accepted new score.
"""
import json

import evaluate


def test_gold_f1_not_below_baseline():
    baseline = json.loads(evaluate.BASELINE.read_text(encoding="utf-8"))
    paths = [p for p in sorted(evaluate.GOLD_DIR.glob("*.json")) if p != evaluate.BASELINE]
    scores, total = evaluate.evaluate(paths)
    problems = [
        f"{name}: {'missed' if link in s.fn_links else 'spurious'} {evaluate.fmt_link(link)}"
        for name, s in scores.items() for link in [*s.fn_links, *s.fp_links]
    ] + [f"{name}: entity {err}" for name, s in scores.items() for err in s.entity_errors]
    assert total.f1 >= baseline["f1"] - 0.005, "\n".join([f"F1 {total.f1:.3f} < baseline {baseline['f1']:.3f}", *problems])
    assert not any(s.entity_errors for s in scores.values()), "\n".join(problems)
