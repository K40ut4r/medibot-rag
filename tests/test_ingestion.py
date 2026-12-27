from medibot.ingestion.chunker import chunk_document, split_page
from medibot.ingestion.cleaner import clean_pages, clean_text, normalize_unicode, reverse_rtl_lines
from medibot.schemas import Page, SourceDocument


def test_nfkc_turns_arabic_presentation_forms_into_letters():
    presentation = "\ufeb3\ufedc\ufeae"  # "سكر" written with presentation-form glyphs
    assert normalize_unicode(presentation) == "سكر"


def test_private_use_bullets_and_ligatures_are_normalised():
    assert normalize_unicode("\uf0b7 e\ufb03cace") == "  efficace"


def test_reverse_rtl_lines_restores_reading_order_and_punctuation():
    visual = "الثاني النوع من ،السكري"
    assert reverse_rtl_lines(visual) == "السكري، من النوع الثاني"


def test_reverse_rtl_lines_leaves_latin_lines_alone():
    assert reverse_rtl_lines("Type 2 diabetes") == "Type 2 diabetes"


def test_repeated_headers_and_page_numbers_are_removed():
    topics = ["salt", "sugar", "fat", "fibre", "water", "sleep"]
    pages = [Page("d", i + 1, f"Guide national HTA - page {i + 1}\nAdvice about {w}.\n{i + 1}") for i, w in enumerate(topics)]
    cleaned = clean_pages(pages)
    assert [p.text for p in cleaned] == [f"Advice about {w}." for w in topics]


def test_hyphenated_words_are_rejoined_and_toc_lines_dropped():
    text = "La préven-\ntion du diabète\nSommaire ........ 12"
    assert clean_text(text) == "La prévention du diabète"


def test_split_page_respects_size_and_keeps_all_content():
    text = "\n\n".join(f"Sentence number {i} talks about healthy eating habits." for i in range(40))
    chunks = split_page(text, chunk_size=300, overlap=60)
    assert all(len(c) <= 300 for c in chunks)
    assert "Sentence number 0 " in chunks[0] and "Sentence number 39 " in chunks[-1]
    assert len(chunks) > 3


def test_chunks_carry_document_metadata_and_page():
    doc = SourceDocument(id="who-x", file="x.pdf", title="Healthy diet", publisher="WHO", language="en",
                         topics=["nutrition"], audience="public", url="https://example.org/x.pdf")
    pages = [Page("who-x", 3, "Eat at least 400 g of fruit and vegetables per day. " * 3)]
    chunks = chunk_document(doc, pages, chunk_size=900, overlap=100, min_chars=20)
    assert len(chunks) == 1
    c = chunks[0]
    assert (c.id, c.page, c.title, c.publisher, c.language) == ("who-x:p3:c0", 3, "Healthy diet", "WHO", "en")


def test_tiny_fragments_are_dropped():
    doc = SourceDocument(id="d", file="d.pdf", title="t", publisher="p", language="en", topics=[], audience="public")
    assert chunk_document(doc, [Page("d", 1, "Figure 2")], min_chars=80) == []
