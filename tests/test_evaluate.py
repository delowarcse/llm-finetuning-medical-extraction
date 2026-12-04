import json

from medextract.cli import build_parser
from medextract.data import read_jsonl, write_jsonl
from medextract.evaluate import report, run_system, select_shots
from medextract.prompts import format_target


class OracleExtractor:
    """Returns the gold target for known texts; counts calls to check resuming."""

    def __init__(self, records, broken_ids=()):
        self.by_text = {r["text"]: r for r in records}
        self.broken = set(broken_ids)
        self.calls = 0

    def timed_batch(self, texts):
        self.calls += len(texts)
        out = []
        for t in texts:
            r = self.by_text[t]
            out.append("sorry" if r["id"] in self.broken else format_target(r["target"]))
        return out, [10] * len(texts), 0.5 * len(texts)


def test_run_system_resumes(tmp_path, records):
    ex = OracleExtractor(records)
    run_system("oracle", ex, records[:1], tmp_path, batch_size=1)
    run_system("oracle", ex, records, tmp_path, batch_size=1)
    assert ex.calls == 2  # second run only did the missing document
    rows = read_jsonl(tmp_path / "oracle.jsonl")
    assert [r["id"] for r in rows] == ["100", "200"]


def test_report_compares_systems(tmp_path, records):
    write_jsonl(tmp_path / "test.jsonl", records)
    run_system("oracle", OracleExtractor(records), records, tmp_path / "preds")
    run_system("half", OracleExtractor(records, broken_ids={"200"}), records, tmp_path / "preds")
    md, res = report(
        ["half", "oracle", "missing"], tmp_path / "preds", tmp_path / "test.jsonl", "oracle"
    )
    assert res["oracle"]["entities"]["f1"] == 1.0
    assert res["half"]["json_valid"] == 0.5
    assert "missing" not in res
    assert "| oracle |" in md and "Paired bootstrap" in md
    json.dumps(res)  # serialisable


def test_select_shots_prefers_short_with_relations(records):
    shots = select_shots(records, 1)
    assert len(shots) == 1 and shots[0]["target"]["relations"]
    assert shots[0]["id"] == "200"  # the shorter abstract


def test_cli_parser():
    a = build_parser().parse_args(["eval", "--name", "zero-shot", "--limit", "5"])
    assert a.name == "zero-shot" and a.limit == 5 and a.shots == 0
