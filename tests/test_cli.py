import json

from llmrouter.cli import main


def test_models(capsys):
    assert main(["models"]) == 0
    assert "large" in capsys.readouterr().out


def test_gen(tmp_path, capsys):
    out = tmp_path / "w.jsonl"
    assert main(["gen", "--n", "12", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 12


def test_route_prints_decisions(capsys):
    assert main(["route", "Translate the word 'water' into Spanish.", "--no-faults"]) == 0
    text = capsys.readouterr().out
    assert "classified" in text and "completed" in text and "via small" in text


def test_route_json(capsys):
    main(["route", "Explain OAuth refresh tokens with an example.", "--json", "--no-faults"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert all(json.loads(line)["request_id"] == "adhoc" for line in lines)


def test_eval_gate_passes_and_fails(capsys):
    assert main(["eval", "--policy", "classifier", "--min-quality", "0.85",
                 "--max-cost", "3.0", "--max-failed", "0"]) == 0
    assert main(["eval", "--policy", "always-small", "--min-quality", "0.85"]) == 1
    assert "GATE FAILED" in capsys.readouterr().err


def test_eval_log_and_explain(tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    assert main(["eval", "--policy", "cascade", "--log", str(log)]) == 0
    assert main(["explain", str(log), "--request", "r005"]) == 0
    assert "planned" in capsys.readouterr().out
    assert main(["explain", str(log), "--request", "nope"]) == 1


def test_full_comparison_json(capsys):
    assert main(["eval", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {"policies", "ablation", "cascade_sweep", "classifier_accuracy"} <= set(data)
