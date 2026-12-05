"""The widgets are strings; what matters is that they say the right thing and never let text from a document become markup."""
import re

import pytest

from frontend import theme

HOSTILE = '<script>alert("x")</script> & "quoted" \'single\''


def test_everything_that_comes_from_text_is_escaped():
    out = "".join([theme.quote_block(HOSTILE), theme.citation(HOSTILE, "VERIFIED", HOSTILE, [(HOSTILE, True)]),
                 theme.hero(HOSTILE, HOSTILE, HOSTILE), theme.banner(HOSTILE), theme.checks([(HOSTILE, False)]),
                 theme.stamp(HOSTILE), theme.meter(HOSTILE)])
    assert "<script" not in out and "alert(" in out and "&lt;script&gt;" in out and "&quot;quoted&quot;" in out


def test_the_meter_lights_the_right_number_of_segments():
    for level, lit in (("LOW", 1), ("MEDIUM", 2), ("HIGH", 3)):
        m = theme.meter(level)
        assert len(re.findall(rf'seg on-{level}', m)) == lit and f'value {level}"' in m and ">" + level + "<" in m
    refused = theme.meter("INSUFFICIENT EVIDENCE")
    assert "on-" not in refused and "INSUFFICIENT EVIDENCE" in refused and "REFUSED" in refused


def test_stamps_and_check_chips():
    assert 'lx-stamp VERIFIED' in theme.stamp("VERIFIED") and 'lx-stamp FABRICATED' in theme.stamp("FABRICATED")
    assert "UNVERIFIED" in theme.stamp("something new")                               # an unknown status looks like a failure
    chips = theme.checks([("document", True), ("page", True), ("clause", False)])
    assert chips.count("✅") == 2 and chips.count("❌") == 1 and chips.count('lx-chip bad') == 1


def result(**kw):
    base = {"use_retrieval": True, "abstained": False, "timings": {"retrieval_s": 0.5, "rerank_s": 0.7, "generation_s": 40.04},
            "retrieved": [1, 2, 3], "claims": [{"status": "VERIFIED"}, {"status": "VERIFIED"}], "retry_log": [], "abstention": None}
    return {**base, **kw}


def test_the_pipeline_of_a_normal_answer():
    p = theme.pipeline(result())
    assert p.count('step ok') == 4 and "1.2 s, 3 passages" in p and "40.0 s" in p and "2 of 2 claims verified" in p


def test_the_pipeline_shows_a_retry_and_a_partly_verified_answer():
    p = theme.pipeline(result(claims=[{"status": "VERIFIED"}, {"status": "PARTIAL"}], retry_log=["Attempt 1 rejected"]))
    assert "1 of 2 claims verified, 1 retry" in p and 'step warn' in p
    assert "2 retries" in theme.pipeline(result(retry_log=["a", "b"]))


def test_the_pipeline_of_a_refusal_at_the_gate_never_shows_the_model_as_called():
    r = result(abstained=True, claims=[], abstention={"reasons": ["Best passage relevance (-6.08) is below the threshold (2.50)."]}, timings={"retrieval_s": 0.3})
    p = theme.pipeline(r)
    assert theme.refusal_stage(r) == "gate" and "refused: not enough evidence" in p and "not called" in p and p.count("step skip") == 2


def test_refusals_by_the_model_and_by_the_verifier_are_told_apart():
    model = result(abstained=True, claims=[], abstention={"reasons": ["The model found that the passages do not answer the question."]})
    verifier = result(abstained=True, claims=[], abstention={"reasons": ["The generated answer could not be grounded: none of its citations passed verification."]})
    assert theme.refusal_stage(model) == "model" and "model declined" in theme.pipeline(model)
    assert theme.refusal_stage(verifier) == "verifier" and "refused: nothing could be verified" in theme.pipeline(verifier)


def test_the_pipeline_of_the_no_retrieval_baseline_says_it_is_ungrounded():
    p = theme.pipeline(result(use_retrieval=False, claims=[], retrieved=[]))
    assert "ungrounded" in p and "no citations" in p and p.count("step skip") == 3


def test_the_stylesheet_is_one_balanced_style_block_with_the_brand_colours():
    assert theme.CSS.strip().startswith("<style>") and theme.CSS.strip().endswith("</style>")
    assert theme.CSS.count("{") == theme.CSS.count("}") and theme.GOLD in theme.CSS and theme.GREEN in theme.CSS
    assert "<script" not in theme.CSS and "url(" not in theme.CSS and "@import" not in theme.CSS      # nothing is fetched from elsewhere


# ------------------------------------------------------------------------------ helpers added for the public demo
def test_demo_progress_messages():
    from frontend import ui
    doc = lambda s: {"status": s}
    assert ui.demo_progress([])[2].startswith("Starting the demo")
    assert ui.demo_progress([doc("indexed"), doc("indexing")]) == (1, 2, "Preparing the demo documents: 1 of 2 indexed ...")
    assert ui.demo_progress([doc("indexed")]) == (1, 1, "The demo documents are ready.")
    assert "failed to index" in ui.demo_progress([doc("indexed"), doc("failed")])[2]


def test_the_demo_title_is_the_one_the_deployment_creates_and_sample_questions_need_sample_documents():
    from frontend import ui
    from services import cloud
    assert ui.DEMO_TITLE == cloud.DEMO_TITLE and len(ui.SAMPLE_QUESTIONS) == 3
    d = lambda name, st="indexed": {"filename": name, "status": st}
    assert ui.has_sample_documents([d("GDPR_2016-679.pdf")]) and not ui.has_sample_documents([d("contract.pdf")])
    assert not ui.has_sample_documents([d("gdpr.pdf", "indexing")])
    assert ui.is_hosted({"provider": "openai"}) and not ui.is_hosted({"provider": "ollama"}) and not ui.is_hosted({})
