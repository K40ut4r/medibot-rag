"""Section-aware chunking, noise filters, and format-preserving sentence removal."""

from __future__ import annotations

from medibot.ingestion.chunker import chunk_document, is_bibliography, sections
from medibot.ingestion.cleaner import clean_text
from medibot.ingestion.loader import is_heading
from medibot.language import detect_language
from medibot.safety.response_guard import drop_sentences
from medibot.schemas import Page, SourceDocument

DOC = SourceDocument("emro", "emro.pdf", "Healthy diet", "WHO EMRO", "en", ["nutrition"], "public", 2011)
BODY = "Eat at least five small meals and snacks each day. Sweeten foods with sugar, jam or honey to increase energy."


def test_heading_detection_uses_size_and_bold():
    assert is_heading("Box 1.2 Key recommendations for underweight individuals", 11.0, True, 9.0)
    assert is_heading("KEY MESSAGES", 14.0, False, 9.0)
    assert not is_heading("Eat at least five small meals and snacks each day.", 9.0, True, 9.0)  # a bold sentence
    assert not is_heading("Eat at least five small meals", 9.0, False, 9.0)  # body text
    assert not is_heading("12", 14.0, False, 9.0)  # a large page number


def test_chunks_carry_their_section_and_never_mix_sections():
    page = Page("emro", 11, f"Box 1.2 Key recommendations for underweight individuals\n{BODY}\n"
                            f"Box 1.3 Benefits of a healthy body weight\nFeeling energetic and lower risk of disease.",
                ["Box 1.2 Key recommendations for underweight individuals", "Box 1.3 Benefits of a healthy body weight"])
    chunks = chunk_document(DOC, [page], min_chars=20)
    assert [c.section for c in chunks] == ["Box 1.2 Key recommendations for underweight individuals",
                                           "Box 1.3 Benefits of a healthy body weight"]
    assert "jam" in chunks[0].text and "energetic" not in chunks[0].text
    assert chunks[0].search_text.startswith("Box 1.2")  # embedded and reranked with its heading


def test_section_continues_on_the_next_page():
    p1 = Page("emro", 1, "Advice for older adults\nDrink water regularly even without thirst.", ["Advice for older adults"])
    p2 = Page("emro", 2, "Ask a doctor about medicines that make you lose water.", [])
    chunks = chunk_document(DOC, [p1, p2], min_chars=20)
    assert chunks[1].section == "Advice for older adults" and chunks[1].page == 2


def test_long_large_print_paragraph_is_body_text_not_a_heading():
    lines = ["Being underweight or overweight carries with", "it significant risk factors for diseases such as",
             "vitamin deficiencies, diabetes, cardiovascular", "disease and cancer in the whole Region today."]
    parts, current = sections(Page("emro", 3, "\n".join(lines), lines), "Introduction")
    assert current == "Introduction" and parts[0][0] == "Introduction" and "vitamin" in parts[0][1]


def test_bibliography_passages_are_detected():
    refs = ("Smith J, Brown K. Iron in pregnancy. Lancet 2004; 32: 245-50. Dempsey JC, Butler CL. "
            "Obesity 2005; 12: 30-9. Casanueva E, et al. Geneva SCN news, 2002, 25: 37-88. Sachet P. J Gynecol 1997; 26.")
    assert is_bibliography(refs)
    assert not is_bibliography("Adults should do 150 minutes of activity per week (WHO 2020). Children need more.")


def test_inline_urls_and_available_at_lines_are_removed():
    text = "Regular activity protects health.\nAvailable online at https://apps.who.int/iris/x.pdf\nSee www.who.int for more."
    assert clean_text(text) == "Regular activity protects health.\nSee for more."


def test_removing_a_sentence_keeps_the_bullet_list():
    draft = "Main risk factors:\n\n- Overweight [1].\n- Salt over one gram [4].\n- Smoking [4]. It doubles risk [4].\n- Age [4]."
    kept = drop_sentences(draft, lambda s: "one gram" in s or s.startswith("- Smoking"))
    assert kept == "Main risk factors:\n\n- Overweight [1].\n- It doubles risk [4].\n- Age [4]."


def test_function_words_beat_langdetect_on_mixed_text():
    assert detect_language("Original question Rewritten question What causes frequent headaches?", "fr") == "en"
    assert detect_language("Quelles sont les causes des maux de tête ?", "en") == "fr"


def test_manifest_corrections_apply_and_fail_loudly_when_stale():
    import pytest

    from medibot.ingestion.cleaner import apply_corrections

    pages = [Page("sa", 7, "Risk\nmore than grams of 5 salt", ["Risk"])]
    fixed = apply_corrections(pages, [{"page": 7, "find": "more than grams of 5 salt",
                                       "replace": "More than 5 grams of salt a day.", "section": "Risk factors"}])
    assert "More than 5 grams" in fixed[0].text and "Risk factors" in fixed[0].headings
    with pytest.raises(ValueError):
        apply_corrections([Page("sa", 7, "changed text")], [{"page": 7, "find": "grams of 5", "replace": "x"}])


def test_a_number_absent_from_the_cited_source_is_unsupported():
    from medibot.generation.verifier import numbers_missing
    from medibot.schemas import Chunk, Passage

    def passage(text):
        return Passage(Chunk("d:p1:c0", "d", "T", "P", "en", 1, text), 0.9)

    sources = [passage("Limit salt to less than 5 g per day."), passage("Adults aged 18-64 years.")]
    assert numbers_missing("Eat less than 5 g of salt a day [1].", sources) == set()
    assert numbers_missing("Eat less than 1 gram of salt a day [1].", sources) == {"1"}
    assert numbers_missing("This applies to adults aged 18 to 64 [1].", sources) == {"18", "64"}  # cited [1], not [2]
    assert numbers_missing("Adults aged 18 to 64 [2].", sources) == set()


def test_a_figure_cited_to_the_wrong_source_is_recited_not_removed():
    from medibot.generation.verifier import verify
    from medibot.schemas import Chunk, Passage
    from tests.conftest import FakeLLM

    sources = [Passage(Chunk("a:p7:c0", "a", "T", "P", "en", 7, "Risk factors: age over 65, smoking."), 0.9),
               Passage(Chunk("b:p3:c0", "b", "T", "P", "en", 3, "Heredity and stress increase the risk."), 0.7)]
    draft = "Risk rises with age over 65 [2]. Stress also plays a role [2]."
    check = verify(FakeLLM("", "1: SUPPORTED\n2: SUPPORTED\nQUESTION: ANSWERS"), "risk factors?", draft, sources)
    assert check.text == "Risk rises with age over 65 [1]. Stress also plays a role [2]."
    assert not check.removed


def test_no_info_remark_about_missing_details_is_dropped():
    from medibot.safety.response_guard import _NO_INFO

    remark = "Specific limits are mentioned, though the exact duration is not detailed in the provided sources."
    assert any(p.search(remark) for p in _NO_INFO)


def test_bold_list_items_are_kept_as_text_under_their_heading():
    lines = ["Symptoms", "Excessive thirst", "Frequent urination", "Blurred vision",
             "Most people have no symptoms at first and the disease is found by a blood test."]
    page = Page("sa", 1, "\n".join(lines), lines[:4])
    chunks = chunk_document(DOC, [page], min_chars=20)
    assert len(chunks) == 1 and "Excessive thirst" in chunks[0].text and chunks[0].section.startswith("Symptoms")


def test_tables_of_contents_are_detected():
    from medibot.ingestion.chunker import is_table_of_contents

    toc = ("6.1. Complications microvasculaires 6.1.1. Complications ophtalmologiques 6.1.2. Complications "
           "neurologiques 6.1.3. Complications rénales 6.2. Pied diabétique 6.3. Complications cardiovasculaires")
    assert is_table_of_contents(toc)
    assert not is_table_of_contents("1.3. Classification. Le diabète de type 2 est défini par une glycémie à jeun "
                                    "supérieure à 1,26 g/l à deux reprises, ou un syndrome polyuro-polydipsique.")


def test_short_poster_sections_are_merged_not_dropped():
    lines = ["Starting a medication", "What is the name of this medication and what is it for?",
             "Taking my medication", "When should I take this medication?", "Stopping my medication",
             "When should I stop each medication? How long should I take each medication?"]
    page = Page("who", 1, "\n".join(lines), [lines[0], lines[2], lines[4]])
    text = " ".join(c.text for c in chunk_document(DOC, [page], min_chars=80))
    assert "what is it for?" in text and "When should I take" in text and "How long" in text


def test_form_blanks_are_removed():
    assert clean_text("Patient Name: ________________ Date: _______\nAntibiotics do not work for colds.") == \
        "Patient Name: Date\nAntibiotics do not work for colds."
