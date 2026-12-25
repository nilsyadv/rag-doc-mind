import itertools

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from docmind.domain import Chunk, LoadedDocument, Section
from docmind.errors import IngestionError
from docmind.ingestion.chunker import Chunker, load_token_counter


def count_words(text: str) -> int:
    return len(text.split())


def sentences(count: int, words: int, prefix: str = "w") -> list[str]:
    """Every word is unique, so shared words between chunks can only be overlap."""
    return [" ".join(f"{prefix}{s}x{w}" for w in range(words)) + "." for s in range(count)]


def split(*sections: Section, size: int = 50, overlap: int = 20) -> list[Chunk]:
    document = LoadedDocument("notes.pdf", "hash", sections)
    return Chunker(count_words, size, overlap).split(document)


def shared_words(first: Chunk, second: Chunk) -> int:
    return len(set(first.text.split()) & set(second.text.split()))


@pytest.mark.parametrize("words_per_sentence", [3, 7, 10, 25, 60, 500])
@pytest.mark.parametrize("separator", [" ", "\n\n"])
def test_chunks_fit_overlap_and_lose_nothing(words_per_sentence: int, separator: str) -> None:
    text = separator.join(sentences(20, words_per_sentence))
    chunks = split(Section(text))

    assert len(chunks) > 1
    assert all(count_words(chunk.text) <= 50 for chunk in chunks)
    assert all(1 <= shared_words(a, b) <= 10 for a, b in itertools.pairwise(chunks))
    assert {w for chunk in chunks for w in chunk.text.split()} == set(text.split())
    assert all(chunk.text in text for chunk in chunks)


def test_whole_sentences_are_kept_when_they_fit() -> None:
    parts = sentences(12, 10)
    chunks = split(Section(" ".join(parts)))
    assert chunks[0].text == " ".join(parts[0:5])
    assert chunks[1].text == " ".join(parts[4:9])


def test_overlap_can_be_turned_off() -> None:
    chunks = split(Section(" ".join(sentences(12, 10))), overlap=0)
    assert all(shared_words(a, b) == 0 for a, b in itertools.pairwise(chunks))


def test_text_without_spaces_is_still_cut_and_overlapped() -> None:
    text = "".join(chr(0x4E00 + i) for i in range(300))
    chunks = Chunker(len, 50, 20).split(LoadedDocument("a", "h", (Section(text),)))
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert all(set(a.text) & set(b.text) for a, b in itertools.pairwise(chunks))
    assert {c for chunk in chunks for c in chunk.text} == set(text)


def test_long_table_is_cut_between_rows() -> None:
    rows = [f"name{i} | value{i} | unit{i}" for i in range(40)]
    chunks = split(Section("\n".join(rows)))
    assert len(chunks) > 1
    assert all(line in rows for chunk in chunks for line in chunk.text.splitlines())


def test_pdf_chunk_crosses_pages_and_records_the_range() -> None:
    first, second = sentences(1, 20, "a")[0], sentences(1, 20, "b")[0]
    chunks = split(Section(first, page=3), Section(second, page=5))
    assert [(c.page_start, c.page_end) for c in chunks] == [(3, 5)]


def test_pdf_page_numbers_follow_the_text() -> None:
    pages = [Section(" ".join(sentences(10, 10, f"p{n}q")), page=n) for n in (1, 2, 3)]
    for chunk in split(*pages):
        found = {int(word[1]) for word in chunk.text.split()}
        assert (chunk.page_start, chunk.page_end) == (min(found), max(found))


def test_docx_chunks_never_cross_a_heading() -> None:
    chunks = split(Section("One\n\nalpha.", heading="One"), Section("Two\n\nbeta.", heading="Two"))
    assert [(c.heading, c.text) for c in chunks] == [
        ("One", "One\n\nalpha."),
        ("Two", "Two\n\nbeta."),
    ]
    assert [c.page_start for c in chunks] == [None, None]


def test_lone_headings_join_the_text_below() -> None:
    chunks = split(
        Section("Chapter 1", heading="Chapter 1"),
        Section("Averages\n\nMean.", heading="Averages"),
        Section("Appendix", heading="Appendix"),
    )
    assert [(c.heading, c.text) for c in chunks] == [
        ("Averages", "Chapter 1\n\nAverages\n\nMean."),
        ("Appendix", "Appendix"),
    ]


def test_index_and_ids_are_stable_and_unique() -> None:
    section = Section(" ".join(sentences(30, 10)))
    first, again = split(section), split(section)
    assert first == again
    assert [c.index for c in first] == list(range(len(first)))
    assert len({c.id for c in first}) == len(first)


def test_new_settings_give_new_ids() -> None:
    section = Section(" ".join(sentences(30, 10)))
    small = {c.id for c in split(section, size=50)}
    assert small.isdisjoint(c.id for c in split(section, size=80))


def test_token_counter_ignores_the_published_length_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))  # noqa: S106
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.enable_truncation(5)
    tokenizer.enable_padding(length=8)
    monkeypatch.setattr(
        "docmind.ingestion.chunker.Tokenizer",
        type("Fake", (), {"from_pretrained": staticmethod(lambda _name: tokenizer)}),
    )
    count = load_token_counter("any")
    assert (count("one two"), count("word " * 20)) == (2, 20)


def test_unavailable_tokenizer_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_name: str) -> Tokenizer:
        raise Exception("offline")

    monkeypatch.setattr(
        "docmind.ingestion.chunker.Tokenizer",
        type("Fake", (), {"from_pretrained": staticmethod(fail)}),
    )
    with pytest.raises(IngestionError, match="some/model"):
        load_token_counter("some/model")
