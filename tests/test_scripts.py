import json
import random

from make_data import CAUSES, TEST_NOTES, TRAIN_NOTES, make_example
from run import write_report
from score import FIELDS, parse_reply


def test_same_seed_gives_same_data():
    a, b = random.Random(42), random.Random(42)
    assert [make_example(a, True) for _ in range(20)] == [make_example(b, True) for _ in range(20)]


def test_answers_follow_the_priority_rule():
    rng = random.Random(0)
    for test in (False, True):
        for _ in range(300):
            _, user, gold = make_example(rng, test)["messages"]
            answer = json.loads(gold["content"])
            assert list(answer) == FIELDS
            hurt = "was injured" in user["content"] or "hospital" in user["content"]
            amount = answer["amount"]
            expected = "P1" if hurt or amount >= 20000 else "P2" if amount >= 5000 else "P3"
            assert answer["priority"] == expected


def test_test_wording_is_never_used_in_training():
    assert not set(TRAIN_NOTES) & set(TEST_NOTES)
    for train, test in CAUSES.values():
        assert not set(train) & set(test)


def test_parse_reply():
    assert parse_reply('```json\n{"cause": "WTR"}\n```') == {"cause": "WTR"}
    assert parse_reply("no json here") is None
    assert parse_reply('{"cause": ') is None


def test_report_has_one_column_per_run(tmp_path):
    scores = {"total": 40, "valid_json": 40, "cause": 29, "loss_date": 40, "amount": 40, "priority": 22}
    out = tmp_path / "report.md"
    write_report(out, "demo", {"Before": scores, "After": {**scores, "priority": 38}})
    assert "| `priority` | 22/40 | 38/40 |" in out.read_text()
