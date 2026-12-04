import json

import pytest

from medextract.infer import JsonComplete
from medextract.metrics import Parsed, aggregate, paired_bootstrap, parse_output, score_doc


@pytest.mark.parametrize(
    "raw",
    [
        '{"chemicals": ["a"], "diseases": [], "relations": []}',
        '```json\n{"chemicals": ["a"], "diseases": [], "relations": []}\n```',
        'Here you go: {"chemicals": ["a"], "diseases": []} Hope this helps {x}',
    ],
)
def test_parse_output_tolerates_wrapping(raw):
    p = parse_output(raw)
    assert p.valid and p.chemicals == ["a"] and p.relations == []


@pytest.mark.parametrize(
    "raw",
    [
        "no json here",
        '{"chemicals": ["a"], "diseases": [',  # truncated
        '{"chemicals": "a", "diseases": []}',  # wrong type
        '{"chemicals": [], "diseases": [], "relations": [["only one"]]}',
        "[1, 2]",
    ],
)
def test_parse_output_rejects_bad_shapes(raw):
    assert not parse_output(raw).valid


def test_parse_output_accepts_relation_objects():
    p = parse_output(
        '{"chemicals": [], "diseases": [], "relations": [{"chemical": "x", "disease": "y"}]}'
    )
    assert p.relations == [("x", "y")]


def test_score_doc_relations_resolve_through_ids(records):
    rec = records[0]
    # "renal and hepatic toxicity" resolves to both disease ids, so one predicted pair
    # covers both gold relations.
    pred = Parsed(
        valid=True,
        chemicals=["cisplatin"],
        diseases=["Nephrotoxicity", "made-up disease"],
        relations=[("Cisplatin", "renal and hepatic toxicity"), ("Naloxone", "nephrotoxicity")],
    )
    s = score_doc(pred, rec["gold"], rec["text"])
    assert (s.tp["chemicals"], s.fp["chemicals"], s.fn["chemicals"]) == (1, 0, 1)
    assert (s.tp["diseases"], s.fp["diseases"], s.fn["diseases"]) == (1, 1, 1)
    assert (s.tp["relations"], s.fp["relations"], s.fn["relations"]) == (2, 1, 0)
    assert s.n_pred_entities == 3 and s.n_ungrounded == 1  # "made-up disease" is not in the text


def test_invalid_output_scores_as_empty(records):
    s = score_doc(parse_output("garbage"), records[1]["gold"], records[1]["text"])
    assert s.tp["chemicals"] == 0 and s.fn["chemicals"] == 2 and not s.valid


def test_aggregate_and_ci(records):
    good = [score_doc(parse_output(json.dumps(r["target"])), r["gold"], r["text"]) for r in records]
    bad = [score_doc(Parsed(valid=False), r["gold"], r["text"]) for r in records]
    agg = aggregate(good + bad, n_boot=200)
    assert agg["json_valid"] == 0.5
    assert agg["entities"]["precision"] == 1.0 and agg["entities"]["recall"] == 0.5
    lo, hi = agg["entities"]["f1_ci"]
    assert 0.0 <= lo <= agg["entities"]["f1"] <= hi <= 1.0


def test_paired_bootstrap(records):
    good = [score_doc(parse_output(json.dumps(r["target"])), r["gold"], r["text"]) for r in records]
    bad = [score_doc(Parsed(valid=False), r["gold"], r["text"]) for r in records]
    same = paired_bootstrap(good * 10, good * 10, n_boot=300)
    assert all(v > 0.9 for v in same.values())
    diff = paired_bootstrap(good * 10, bad * 10, n_boot=300)
    assert diff["entities"] < 0.01
    with pytest.raises(ValueError):
        paired_bootstrap(good, bad[:1])


@pytest.mark.parametrize(
    ("text", "closed"),
    [
        ('{"a": [1, 2]}', True),
        ('```json\n{"a": {"b": 1}} trailing', True),
        ('{"a": "}"', False),  # brace inside a string does not close
        ('{"a": "x\\"}"', False),
        ("no object", False),
        ('{"a": [', False),
    ],
)
def test_json_complete(text, closed):
    assert JsonComplete.closed(text) is closed
