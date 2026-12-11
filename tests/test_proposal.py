from dsagent.proposal import check_code, parse_reply

from .fakes import GOOD_LR, USES_OS, reply


def test_parse_well_formed_reply():
    p = parse_reply(reply("Use logistic regression.", GOOD_LR, rationale="Signal looks linear."))
    assert p.ok, p.problems
    assert p.hypothesis == "Use logistic regression."
    assert p.rationale == "Signal looks linear."
    assert "def build_pipeline" in p.code


def test_parse_tolerates_missing_code_tag():
    text = "<hypothesis>h</hypothesis>\nHere you go:\n```python\n" + GOOD_LR + "\n```"
    assert parse_reply(text).ok


def test_missing_pieces_are_reported():
    p = parse_reply("I think we should try XGBoost.")
    assert not p.ok
    assert any("no code" in x for x in p.problems)
    assert any("hypothesis" in x for x in p.problems)


def test_static_checks():
    assert any("'os'" in x for x in check_code(USES_OS))
    assert any("build_pipeline" in x for x in check_code("x = 1\n"))
    assert any("syntax error" in x for x in check_code("def build_pipeline(task):\n  return (\n"))
    assert any("open()" in x for x in check_code("def build_pipeline(task):\n    open('f')\n"))
    assert any("__globals__" in x for x in check_code("def build_pipeline(task):\n    return f.__globals__\n"))
    assert check_code(GOOD_LR) == []


def test_code_hash_ignores_trailing_whitespace():
    a = parse_reply(reply("h", GOOD_LR))
    b = parse_reply(reply("other wording", GOOD_LR.replace("\n", "   \n")))
    assert a.code_hash == b.code_hash


def test_template_text_echoed_by_the_model_is_stripped():
    p = parse_reply(reply("One sentence: add class weights.", GOOD_LR,
                          rationale="One or two sentences: the classes are imbalanced."))
    assert p.hypothesis == "add class weights."
    assert p.rationale == "the classes are imbalanced."
