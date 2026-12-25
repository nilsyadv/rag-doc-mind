import itertools
from typing import Any

import pytest
from langchain_core.documents import Document
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from docmind.errors import IngestionError
from docmind.ingestion.chunker import Chunker, load_token_counter


def count_words(text: str) -> int:
    return len(text.split())


def sentences(count: int, words: int, prefix: str = "w") -> list[str]:
    """Every word is unique, so shared words between chunks can only be overlap."""
    return [" ".join(f"{prefix}{s}x{w}" for w in range(words)) + "." for s in range(count)]


def loaded(text: str, source: str = "notes.pdf", **metadata: Any) -> Document:
    return Document(text, metadata={"source": source, "content_hash": "hash", **metadata})


def split(*documents: Document, size: int = 50, overlap: int = 20) -> list[Document]:
    chunker = Chunker(count_words, size, overlap, heading_room=100)
    return chunker.transform_documents(documents)


def shared_words(first: Document, second: Document) -> int:
    return len(set(first.page_content.split()) & set(second.page_content.split()))


def page_range(chunk: Document) -> tuple[int, int]:
    return chunk.metadata["page_start"], chunk.metadata["page_end"]


@pytest.mark.parametrize("words_per_sentence", [3, 7, 10, 25, 60, 500])
@pytest.mark.parametrize("separator", [" ", "\n\n"])
def test_chunks_fit_overlap_and_lose_nothing(words_per_sentence: int, separator: str) -> None:
    text = separator.join(sentences(20, words_per_sentence))
    chunks = split(loaded(text))

    assert len(chunks) > 1
    assert all(count_words(chunk.page_content) <= 50 for chunk in chunks)
    assert all(1 <= shared_words(a, b) <= 10 for a, b in itertools.pairwise(chunks))
    assert {w for chunk in chunks for w in chunk.page_content.split()} == set(text.split())
    assert all(chunk.page_content in text for chunk in chunks)


def test_whole_sentences_are_kept_when_they_fit() -> None:
    parts = sentences(12, 10)
    chunks = split(loaded(" ".join(parts)))
    assert chunks[0].page_content == " ".join(parts[0:5])
    assert chunks[1].page_content == " ".join(parts[4:9])


def test_overlap_can_be_turned_off() -> None:
    chunks = split(loaded(" ".join(sentences(12, 10))), overlap=0)
    assert all(shared_words(a, b) == 0 for a, b in itertools.pairwise(chunks))


def test_text_without_spaces_is_still_cut_and_overlapped() -> None:
    text = "".join(chr(0x4E00 + i) for i in range(300))
    chunks = Chunker(len, 50, 20, heading_room=0).transform_documents([loaded(text)])
    assert all(len(chunk.page_content) <= 50 for chunk in chunks)
    assert all(set(a.page_content) & set(b.page_content) for a, b in itertools.pairwise(chunks))
    assert {c for chunk in chunks for c in chunk.page_content} == set(text)


def test_long_table_is_cut_between_rows() -> None:
    rows = [f"name{i} | value{i} | unit{i}" for i in range(40)]
    chunks = split(loaded("\n".join(rows)))
    assert len(chunks) > 1
    assert all(line in rows for chunk in chunks for line in chunk.page_content.splitlines())


def test_pdf_chunk_crosses_pages_and_records_the_range() -> None:
    first, second = sentences(1, 20, "a")[0], sentences(1, 20, "b")[0]
    chunks = split(loaded(first, page=3), loaded(second, page=5))
    assert [page_range(c) for c in chunks] == [(3, 5)]


def test_pdf_page_numbers_follow_the_text() -> None:
    pages = [loaded(" ".join(sentences(10, 10, f"p{n}q")), page=n) for n in (1, 2, 3)]
    for chunk in split(*pages):
        found = {int(word[1]) for word in chunk.page_content.split()}
        assert page_range(chunk) == (min(found), max(found))


def test_docx_chunks_never_cross_a_heading() -> None:
    chunks = split(loaded("One\n\nalpha.", heading="One"), loaded("Two\n\nbeta.", heading="Two"))
    assert [(c.metadata["heading"], c.page_content) for c in chunks] == [
        ("One", "One\n\nalpha."),
        ("Two", "Two\n\nbeta."),
    ]
    assert not any("page_start" in c.metadata for c in chunks)


def test_lone_headings_join_the_text_below() -> None:
    chunks = split(
        loaded("Chapter 1", heading="Chapter 1"),
        loaded("Averages\n\nMean.", heading="Averages"),
        loaded("Appendix", heading="Appendix"),
    )
    assert [(c.metadata["heading"], c.page_content) for c in chunks] == [
        ("Averages", "Chapter 1\n\nAverages\n\nMean."),
        ("Appendix", "Appendix"),
    ]


def test_heading_is_repeated_in_every_chunk_below_it() -> None:
    text = "Refunds\n\n" + " ".join(sentences(12, 10))
    chunks = split(loaded(text, heading="Refunds"))
    assert len(chunks) > 1
    assert all(c.page_content.startswith("Refunds\n\n") for c in chunks)
    assert all(c.page_content.count("Refunds") == 1 for c in chunks)


@pytest.mark.parametrize(("room", "start"), [(6, "Refund\n\n"), (0, "w")])
def test_long_heading_is_cut_to_the_room_left(room: int, start: str) -> None:
    text = "Refund policy\n\n" + " ".join(sentences(12, 10))
    chunker = Chunker(count_words, 50, 20, heading_room=room)
    chunks = chunker.transform_documents([loaded(text, heading="Refund policy")])
    assert all(c.page_content.startswith(start) for c in chunks[1:])


def test_files_are_kept_apart() -> None:
    chunks = split(
        loaded("One.", page=1),
        loaded("Two.", source="other.pdf", page=1),
        loaded("Lone", source="a.docx", heading="Lone"),
        loaded("Three.", source="b.docx"),
    )
    assert [(c.metadata["source"], c.metadata["chunk_index"], c.page_content) for c in chunks] == [
        ("notes.pdf", 0, "One."),
        ("other.pdf", 0, "Two."),
        ("a.docx", 0, "Lone"),
        ("b.docx", 0, "Three."),
    ]


def test_index_and_ids_are_stable_and_unique() -> None:
    section = loaded(" ".join(sentences(30, 10)))
    first, again = split(section), split(section)
    assert first == again
    assert [c.metadata["chunk_index"] for c in first] == list(range(len(first)))
    assert len({c.id for c in first}) == len(first)


def test_new_settings_give_new_ids() -> None:
    section = loaded(" ".join(sentences(30, 10)))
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
