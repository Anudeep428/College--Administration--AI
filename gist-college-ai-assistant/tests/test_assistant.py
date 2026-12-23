"""
Automated tests for the GIST College Administration AI Assistant.

Verifies key facts, FAQ matching, retrieval quality, and latency so the
project is reliable and demo-ready.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import CollegeAssistant


ASSISTANT = CollegeAssistant()


def ask(q: str) -> dict:
    return ASSISTANT.ask(q)


def _contains(answer: str, *fragments: str) -> bool:
    low = answer.lower()
    return all(f.lower() in low for f in fragments)


# --------------------------------------------------------------------------- #
# Core facts
# --------------------------------------------------------------------------- #
def test_established_and_management():
    r = ask("When was GIST established and who manages it?")
    assert _contains(r["answer"], "2008"), r["answer"]
    assert _contains(r["answer"], "Ushodaya Educational Society"), r["answer"]


def test_principal_found():
    r = ask("Who is the principal of GIST?")
    assert _contains(r["answer"], "D. Srinivas"), r["answer"]
    assert _contains(r["answer"], "principal@gist.edu.in"), r["answer"]


def test_director_and_secretary():
    r = ask("Who is the director and secretary of GIST?")
    assert _contains(r["answer"], "G. Subba Rao"), r["answer"]
    assert _contains(r["answer"], "N. Sudhakar Reddy"), r["answer"]


def test_address_and_phone():
    r = ask("What is the address and phone number of GIST college?")
    assert _contains(r["answer"], "Gangavaram"), r["answer"]
    assert _contains(r["answer"], "524137"), r["answer"]
    assert _contains(r["answer"], "9912445846"), r["answer"]


def test_email_and_website():
    r = ask("What is the email address and official website of GIST?")
    assert _contains(r["answer"], "geethanjali@gist.edu.in"), r["answer"]
    assert _contains(r["answer"], "gist.edu.in"), r["answer"]


def test_counselling_code():
    r = ask("What is the AP EAPCET counselling code for GIST?")
    assert _contains(r["answer"], "GTNN"), r["answer"]


def test_naac_grade():
    r = ask("Is GIST NAAC accredited and what grade does it have?")
    assert _contains(r["answer"], "NAAC"), r["answer"]
    assert _contains(r["answer"], "A"), r["answer"]


def test_autonomy_status():
    r = ask("Is GIST autonomous and which university is it affiliated to?")
    assert _contains(r["answer"], "autonomous"), r["answer"]
    assert _contains(r["answer"], "JNTUA"), r["answer"]


def test_nba_accreditation():
    r = ask("Which programmes of GIST are NBA accredited?")
    assert _contains(r["answer"], "ECE"), r["answer"]
    assert _contains(r["answer"], "EEE"), r["answer"]
    assert _contains(r["answer"], "Mechanical"), r["answer"]


def test_cse_fee_2025():
    r = ask("What is the 2025–26 B.Tech CSE fee?")
    assert _contains(r["answer"], "55,200"), r["answer"]


def test_fee_category_b():
    r = ask("What is the Category B management quota fee at GIST?")
    assert _contains(r["answer"], "1,65,600"), r["answer"]


def test_admission_requirements():
    r = ask("What are the B.Tech admission requirements at GIST?")
    assert _contains(r["answer"], "PCM"), r["answer"]
    assert _contains(r["answer"], "45%"), r["answer"]
    assert _contains(r["answer"], "EAPCET"), r["answer"]


def test_placement_info():
    r = ask("What is the highest placement package and top recruiters at GIST?")
    assert _contains(r["answer"], "7 LPA"), r["answer"]
    assert _contains(r["answer"], "TCS"), r["answer"]
    assert _contains(r["answer"], "Infosys"), r["answer"]


def test_courses_intake():
    r = ask("What B.Tech courses are offered at GIST?")
    assert _contains(r["answer"], "Computer Science"), r["answer"]
    assert _contains(r["answer"], "ECE"), r["answer"]


def test_timings():
    r = ask("What are the college timings of GIST?")
    assert _contains(r["answer"], "9:30"), r["answer"]
    assert _contains(r["answer"], "4:30"), r["answer"]


def test_hostel_and_transport():
    r = ask("Does GIST have hostels and transport?")
    assert _contains(r["answer"], "hostel"), r["answer"]
    assert _contains(r["answer"], "bus"), r["answer"]


def test_diploma_and_mtech():
    r = ask("Does GIST offer diploma and M.Tech courses?")
    assert _contains(r["answer"], "Diploma"), r["answer"]
    assert _contains(r["answer"], "M.Tech"), r["answer"]


# --------------------------------------------------------------------------- #
# Performance / speed
# --------------------------------------------------------------------------- #
def test_faq_is_instant_and_accurate():
    r = ask("What is GIST college?")
    assert r["mode"] == "faq", r
    assert r["latency_ms"] < 500, f"too slow: {r['latency_ms']} ms"
    assert _contains(r["answer"], "2008"), r["answer"]


def test_retrieval_latency_fast():
    # Unmatched phrasing forces retrieval (not FAQ) -> still must be fast.
    r = ask("Tell me about the college's highest salary package offered recently")
    assert r["latency_ms"] < 1000, f"too slow: {r['latency_ms']} ms"
    assert r["answer"]


def test_all_get_fast():
    questions = [
        "Where is GIST located?",
        "What is the EAPCET code?",
        "Who are the HODs?",
        "What are the library timings?",
        "What is the total B.Tech fee?",
    ]
    for q in questions:
        r = ask(q)
        assert r["latency_ms"] < 1000, f"{q} took {r['latency_ms']} ms"


if __name__ == "__main__":
    import traceback

    passed = failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print(f"✅ PASS  {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"❌ FAIL  {name}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
