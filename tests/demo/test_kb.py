import pytest
from demo.kb import KnowledgeBase, detect_procedure

kb = KnowledgeBase()

# 16 questions I wrote while building the synonym list, so this is a regression test and NOT an unbiased accuracy figure.
CASES = [
 ("What should I eat before my colonoscopy?", "colonoscopy", "The day before"),
 ("Can I have red jello before my colonoscopy", "colonoscopy", "Drinks and colors to avoid"),
 ("Who drives me home after a colonoscopy", "colonoscopy", "Getting home afterwards"),
 ("Do I need to fast for an MRI?", "mri", "Eating and drinking"),
 ("I have a pacemaker, is that a problem for my MRI", "mri", "Metal and implants"),
 ("I'm claustrophobic, what about the MRI", "mri", "If you feel anxious in small spaces"),
 ("How long does the CT scan take?", "ct", "During the scan"),
 ("I have kidney problems, should I tell someone before the CT", "ct", "Tell the staff before the scan"),
 ("Can I drink coffee before blood work", "blood-work", "Water is allowed"),
 ("How many hours do I fast for blood work", "blood-work", "How long to fast"),
 ("When can I eat after my surgery prep, what about water", "surgery", "Eating and drinking before anesthesia"),
 ("Do I need someone to take me home after surgery?", "surgery", "Your ride home"),
 ("What should I bring to my appointment", None, "What to bring"),
 ("How do I cancel my appointment", None, "Rescheduling and cancelling"),
 ("What time should I arrive", None, "Arrival and check-in"),
 ("Which medications should I stop before surgery?", "surgery", "Medications"),
]


@pytest.mark.parametrize("q,proc,section", CASES)
def test_expected_section_is_in_top_four(q, proc, section):
    assert detect_procedure([q]) == proc or proc is None
    assert section in [h["section"] for h in kb.search(q, procedure=detect_procedure([q]))]


@pytest.mark.parametrize("q", ["what is the capital of France", "tell me a joke", "how do I fix my car"])
def test_off_topic_finds_nothing(q):
    assert kb.search(q) == []


def test_fasting_before_surgery_is_surgery_not_blood_work():
    assert detect_procedure(["fasting before my surgery"]) == "surgery"
    assert detect_procedure(["fasting blood test tomorrow"]) == "blood-work"


def test_every_document_is_marked_fictional():
    from demo.kb import KB_DIR
    for p in KB_DIR.glob("*.md"):
        assert "Fictional demo content" in p.read_text(encoding="utf-8"), p.name
