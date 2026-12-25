"""Score adjective linking against the annotated texts in tests/gold/.

Each gold file is JSON: {"text": ..., "links": [{"adjective": lemma, "target": entity key,
"sent": sentence number}, ...], "entities": {key: {"kind": ..., "mentions": n}}} — the
last part is optional. Lemmas are compared lowercased with ё folded to е.

tests/gold/corpus/*.json hold longer real texts, annotated by surface form: a list of
{"title", "form", "text", "links": [{"unit", "adjective", "targets": [accepted nouns]}],
"finite": [[unit, verb], ...], "nominal": [...], "nominative": [...], "nominal_optional":
[...]}. ``unit`` is the line number in verse and the sentence number in prose; words
under "nominal_optional" are defensible either way and never scored. The analyser is far from perfect on them, on purpose. Tune
rules on ``*_dev.json`` only and keep ``*_test.json`` for checking the result.

    .venv/bin/python evaluate.py                 # table + missed/spurious links
    .venv/bin/python evaluate.py --details       # also every error on the corpus
    .venv/bin/python evaluate.py --min-f1 0.9    # exit 1 below the threshold
    .venv/bin/python evaluate.py --update-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

GOLD_DIR = Path(__file__).parent / "tests" / "gold"
CORPUS_DIR = GOLD_DIR / "corpus"
BASELINE = GOLD_DIR / "baseline.json"

Link = tuple[str, str, int]   # (adjective lemma, entity key, sentence id)


def fold(word: str) -> str:
    return word.lower().replace("ё", "е")


@dataclass
class Gold:
    name: str
    text: str
    links: Counter
    entities: dict[str, dict]


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    fp_links: list[Link] = field(default_factory=list)
    fn_links: list[Link] = field(default_factory=list)
    entity_errors: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def add(self, other: "Score") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def load_gold(path: Path) -> Gold:
    data = json.loads(path.read_text(encoding="utf-8"))
    links = Counter((fold(l["adjective"]), fold(l["target"]), int(l["sent"])) for l in data["links"])
    return Gold(path.stem, data["text"], links, data.get("entities", {}))


def predict(analyzer, text: str) -> tuple[Counter, dict[str, dict]]:
    result = analyzer.analyze(text)
    links: Counter = Counter()
    entities = {}
    for e in result.entities:
        entities[fold(e.key)] = {"kind": e.kind, "mentions": e.mentions}
        for g in e.adjectives:
            for m in g.mentions:
                links[(fold(g.lemma), fold(e.key), m.sent_id)] += 1
    return links, entities


def score(gold: Gold, links: Counter, entities: dict[str, dict]) -> Score:
    s = Score()
    for link, n in gold.links.items():
        got = links.get(link, 0)
        s.tp += min(n, got)
        if got < n:
            s.fn += n - got
            s.fn_links.extend([link] * (n - got))
    for link, n in links.items():
        extra = n - gold.links.get(link, 0)
        if extra > 0:
            s.fp += extra
            s.fp_links.extend([link] * extra)
    for key, expected in gold.entities.items():
        actual = entities.get(fold(key))
        if actual is None:
            s.entity_errors.append(f"{key}: missing")
            continue
        for k, v in expected.items():
            if actual.get(k) != v:
                s.entity_errors.append(f"{key}: {k} {actual.get(k)!r} != {v!r}")
    return s


def evaluate(paths: list[Path]) -> tuple[dict[str, Score], Score]:
    from text_analysis import get_analyzer
    analyzer = get_analyzer()
    scores: dict[str, Score] = {}
    total = Score()
    for path in paths:
        gold = load_gold(path)
        scores[gold.name] = score(gold, *predict(analyzer, gold.text))
        total.add(scores[gold.name])
    return scores, total


def score_corpus_text(analyzer, item: dict) -> dict[str, Score]:
    """Adjective links, finite verbs and nominal predicates of one corpus text, by surface form."""
    result = analyzer.analyze(item["text"], form=item["form"])
    unit = {t.id: t.line_id if item["form"] == "verse" else t.sent_id for t in result.tokens}
    links = Counter((fold(m.text), fold(m.target_text), unit[m.token_id])
                    for e in result.entities for g in e.adjectives for m in g.mentions)
    link_score = Score()
    for gold in item["links"]:
        adj, targets, n = fold(gold["adjective"]), [fold(t) for t in gold["targets"]], gold["unit"]
        found = next(((adj, t, n) for t in targets if links[(adj, t, n)] > 0), None)
        if found:
            links[found] -= 1
            link_score.tp += 1
        else:
            link_score.fn += 1
            link_score.fn_links.append((adj, "/".join(targets), n))
    link_score.fp_links = list(links.elements())
    link_score.fp = len(link_score.fp_links)

    predicates = Counter((fold(m.text), m.kind, unit[m.token_id]) for m in result.predication.mentions)
    optional = {(n, fold(w)) for n, w in item["nominal_optional"]}
    return {
        "links": link_score,
        "finite": _score_words(item, predicates, ("finite",)),
        "nominal": _score_words(item, predicates, ("nominal", "nominative"), optional),
    }


def _score_words(item: dict, predicates: Counter, kinds: tuple[str, ...], optional: set = frozenset()) -> Score:
    gold = Counter((fold(w), kind, n) for kind in kinds for n, w in item[kind])
    found = Counter({(w, kind, n): c for (w, kind, n), c in predicates.items()
                     if kind in kinds and (n, w) not in optional})
    s = Score(tp=(gold & found).total(), fp_links=list((found - gold).elements()),
              fn_links=list((gold - found).elements()))
    s.fp, s.fn = len(s.fp_links), len(s.fn_links)
    return s


def evaluate_corpus() -> dict[str, dict[str, Score]]:
    """{file stem: {"links": Score, "finite": Score, "nominal": Score}} over tests/gold/corpus/."""
    from text_analysis import get_analyzer
    analyzer = get_analyzer()
    out: dict[str, dict[str, Score]] = {}
    for path in sorted(CORPUS_DIR.glob("*.json")):
        totals = out[path.stem] = {"links": Score(), "finite": Score(), "nominal": Score()}
        for item in json.loads(path.read_text(encoding="utf-8")):
            for task, s in score_corpus_text(analyzer, item).items():
                totals[task].add(s)
                totals[task].fp_links += [(a, t, f"{item['title']} {n}") for a, t, n in s.fp_links]
                totals[task].fn_links += [(a, t, f"{item['title']} {n}") for a, t, n in s.fn_links]
    return out


def fmt_link(link: Link) -> str:
    adj, target, sent = link
    return f"sent {sent}: {adj} → {target}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--min-f1", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="print totals as JSON only")
    parser.add_argument("--details", action="store_true", help="list every error on the corpus")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    paths = sorted(GOLD_DIR.glob("*.json"))
    paths = [p for p in paths if p != BASELINE]
    scores, total = evaluate(paths)
    summary = {"f1": round(total.f1, 4), "precision": round(total.precision, 4),
               "recall": round(total.recall, 4), "links": total.tp + total.fn}
    corpus = evaluate_corpus()
    summary["corpus"] = {
        name: {task: {"f1": round(s.f1, 4), "precision": round(s.precision, 4), "recall": round(s.recall, 4)}
               for task, s in tasks.items()}
        for name, tasks in corpus.items()
    }

    if args.json:
        print(json.dumps(summary))
    else:
        print(f"{'file':20} {'P':>6} {'R':>6} {'F1':>6} {'fp':>3} {'fn':>3}")
        for name, s in [*scores.items(), ("total", total)]:
            print(f"{name:20} {s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} {s.fp:3d} {s.fn:3d}")
        for name, s in scores.items():
            for link in s.fn_links:
                print(f"  {name}: missed   {fmt_link(link)}")
            for link in s.fp_links:
                print(f"  {name}: spurious {fmt_link(link)}")
            for err in s.entity_errors:
                print(f"  {name}: entity   {err}")
        print()
        for name, tasks in corpus.items():
            for task, s in tasks.items():
                print(f"{name + ' ' + task:20} {s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} {s.fp:3d} {s.fn:3d}")
        if args.details:
            for name, tasks in corpus.items():
                for s in tasks.values():
                    for kind, items in (("missed", s.fn_links), ("spurious", s.fp_links)):
                        for adj, target, where in items:
                            print(f"  {name}: {kind:8} {adj} → {target}  [{where}]")
    if args.update_baseline:
        BASELINE.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written to {BASELINE}")
    if args.min_f1 is not None and total.f1 < args.min_f1:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
