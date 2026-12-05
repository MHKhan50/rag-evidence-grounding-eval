import json

from groundeval import data as D, metrics as M
from groundeval.models import parse_cited
from groundeval.run import run_model, summarise

EX = {"_id": "q1", "question": "Which city hosts the tower?", "answer": "Paris", "type": "bridge",
      "supporting_facts": [["Tower", 0], ["City", 1]],
      "context": [["City", ["Paris is a city.", "It is in France."]], ["Tower", ["The tower is in Paris.", "It is tall."]]]}


def test_normalise_official_and_hf_layouts_agree():
    a = D._normalise(EX)
    hf = {"id": "q1", "question": EX["question"], "answer": "Paris", "type": "bridge",
          "supporting_facts": {"title": ["Tower", "City"], "sent_id": [0, 1]},
          "context": {"title": ["City", "Tower"], "sentences": [EX["context"][0][1], EX["context"][1][1]]}}
    assert a == D._normalise(hf) and a["gold"] == ["P1S2", "P2S1"]
    assert "[P2S1] The tower is in Paris." in D.render(a)


def test_metrics_and_check():
    ex = D._normalise(EX)
    assert M.em("the Paris.", "Paris") == 1 and M.f1("Paris France", "Paris") == 2 / 3
    assert M.citation_scores(["P2S1", "P2S2"], ex["gold"])["cite_p"] == 0.5
    assert M.supported("Paris", ["P2S1"], ex) and not M.supported("Paris", ["P2S2"], ex)
    assert not M.supported("Paris", ["P9S9"], ex) and M.supported("yes", ["P1S1"], ex)


def test_parse_cited_is_tolerant():
    assert parse_cited('{"answer": "Paris", "citations": ["[p2s1]"]}')["citations"] == ["P2S1"]
    assert parse_cited("not json")["valid_json"] is False


def test_run_resumes_and_summarises(tmp_path):
    ex = D._normalise(EX)
    sample = tmp_path / "s.jsonl"; sample.write_text(json.dumps(ex) + "\n")
    calls = []

    def fake(model, system, user, json_mode):
        calls.append(json_mode)
        return '{"answer": "Paris", "citations": ["P2S1"]}' if json_mode else "Paris"

    run_model("stub:1b", [ex], str(tmp_path), ask=fake)
    run_model("stub:1b", [ex], str(tmp_path), ask=fake)          # second run skips the finished question
    assert calls == [False, True]
    r = summarise(str(tmp_path), str(sample))["stub:1b"]
    assert r["em_cite"] == 1 and r["check_coverage"] == 1 and r["cite_p"] == 1
