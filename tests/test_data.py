from medextract.data import build_gold, build_target, read_jsonl, write_jsonl
from medextract.metrics import aggregate, parse_output, score_doc
from medextract.prompts import format_target
from medextract.text import norm


def test_parse_pubtator(docs):
    assert [d.pmid for d in docs] == ["100", "200"]
    d = docs[0]
    assert d.text.startswith("Cisplatin-induced nephrotoxicity in rats. Cisplatin caused")
    assert len(d.mentions) == 6
    assert d.relations == [("D002945", "D007674"), ("D002945", "D056486")]
    composite = d.mentions[3]
    assert composite.ids == ("D007674", "D056486")
    for doc in docs:
        for m in doc.mentions:
            assert doc.text[m.start : m.end] == m.text


def test_build_target_dedupes_case_insensitively_and_keeps_order(docs):
    t = build_target(docs[0])
    assert t["chemicals"] == ["Cisplatin", "Naloxone"]
    assert t["diseases"] == ["nephrotoxicity", "renal and hepatic toxicity"]
    # Relations use the first surface form of each MeSH id; D056486 (hepatic toxicity) is
    # first named by the composite mention.
    assert t["relations"] == [
        ["Cisplatin", "nephrotoxicity"],
        ["Cisplatin", "renal and hepatic toxicity"],
    ]
    t2 = build_target(docs[1])
    assert t2["diseases"] == ["Seizures"]
    assert t2["chemicals"] == ["bupivacaine", "[3H]-foo"]
    assert t2["relations"] == [["bupivacaine", "Seizures"]]


def test_build_gold_maps_names_to_ids(docs):
    g = build_gold(docs[0])
    assert g["name2id"]["diseases"]["renal and hepatic toxicity"] == ["D007674", "D056486"]
    assert g["relations"] == [["D002945", "D007674"], ["D002945", "D056486"]]
    # Unlinked mentions keep their name but contribute no id.
    g2 = build_gold(docs[1])
    assert g2["name2id"]["chemicals"]["[3h]-foo"] == []


def test_gold_target_scores_perfectly(records):
    """The training target, scored against gold, must be F1 = 1 on every field."""
    scores = [
        score_doc(parse_output(format_target(r["target"])), r["gold"], r["text"]) for r in records
    ]
    agg = aggregate(scores, n_boot=0)
    for k in ("chemicals", "diseases", "relations", "entities"):
        assert agg[k]["f1"] == 1.0, k
    assert agg["hallucination"] == 0.0


def test_norm():
    assert norm("  Naloxone. ") == "naloxone"
    assert norm("[3H]-naloxone") == "[3h]-naloxone"
    assert norm("renal\n  failure") == "renal failure"


def test_jsonl_roundtrip(tmp_path, records):
    p = tmp_path / "x.jsonl"
    assert write_jsonl(p, records) == 2
    assert read_jsonl(p) == records
