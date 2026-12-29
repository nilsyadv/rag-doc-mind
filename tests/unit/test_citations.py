import json

import pytest
from langchain_core.documents import Document

from docmind.domain import NOT_FOUND, Answer, CheckedStatement, ModelAnswer, Quote, Statement
from docmind.generation.citations import check_answer

RETURNS = "Items can be returned within 30 days. Sale items cannot be returned."
CHUNKS = [
    Document(RETURNS, metadata={"source": "a.docx", "heading": "Returns"}),
    Document("Staff get 1,000 euros on 05.01.2026.", metadata={"source": "b.pdf"}),
    Document("商品は30日以内に返品できます。", metadata={"source": "c.txt"}),
]


def said(text: str, *quotes: tuple[int, str]) -> Statement:
    return Statement(text=text, quotes=[Quote(source=n, quote=quote) for n, quote in quotes])


def check(*statements: Statement, partial: bool = False) -> Answer:
    reply = ModelAnswer(found=True, statements=list(statements), partial=partial, confidence="high")
    return check_answer(reply, CHUNKS, "")


GOOD_QUOTE = (1, "can be returned within 30 days")
GOOD = said("Within 30 days.", GOOD_QUOTE)


def test_citations_are_built_from_the_quotes() -> None:
    answer = check(
        said("You get 1000 euros, and 30 days.", (2, "Staff get 1,000 euros"), GOOD_QUOTE),
        said("Not for sale items.", (1, "Sale items cannot be returned.")),
        partial=True,
    )
    assert answer.statements == (
        CheckedStatement(text="You get 1000 euros, and 30 days.", citations=(1, 2)),
        CheckedStatement(text="Not for sale items.", citations=(1,)),
    )
    assert answer.text == "You get 1000 euros, and 30 days. Not for sale items."
    assert answer.partial
    assert [(c.number, c.source, c.quotes) for c in answer.citations] == [
        (1, "a.docx", (GOOD_QUOTE[1], "Sale items cannot be returned.")),
        (2, "b.pdf", ("Staff get 1,000 euros",)),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        said("Within 90 days.", GOOD_QUOTE),
        said("Within 30 days, for 5 euros.", GOOD_QUOTE),
        said("Shipping is free."),
        said("Shipping is free.", (1, "Shipping is always free")),
        said("Within 30 days.", (1, "returned in 30 days")),
        said("Within 30 days.", (0, GOOD_QUOTE[1])),
        said("Within 30 days.", (4, GOOD_QUOTE[1])),
        said("Within 30 days.", GOOD_QUOTE, (1, "invented words are here")),
        said("Yes.", (1, "Items can")),
        said("Yes.", (1, "")),
        said("Within 0 days.", (1, "0 days. Sale items")),
        said("Yes.", (1, "ems can be returned")),
        said("They get 000 euros.", (2, "000 euros on 05.01.2026")),
        said(" ", GOOD_QUOTE),
    ],
    ids=[
        "wrong number",
        "extra number",
        "no quote",
        "invented quote",
        "changed quote",
        "source 0",
        "source not sent",
        "one of two quotes invented",
        "short quote",
        "empty quote",
        "part of a number",
        "part of a word",
        "part of a long number",
        "empty statement",
    ],
)
def test_one_unsupported_statement_rejects_the_whole_answer(bad: Statement) -> None:
    assert check(GOOD).found
    assert check(GOOD, bad) == NOT_FOUND


def test_answer_without_statements_is_not_found() -> None:
    assert check() == NOT_FOUND


def test_model_can_say_not_found() -> None:
    reply = ModelAnswer(found=False, statements=[GOOD], partial=False, confidence="low")
    assert check_answer(reply, CHUNKS, "") == NOT_FOUND


@pytest.mark.parametrize(
    "good",
    [
        said("Within 30 days.", (1, "ITEMS can be\n returned within 30 days")),
        said("Within 30 days. [7]", (1, "“can be returned within 30 days.”")),
        said("On 05.01.2026.", (2, "on 05.01.2026.")),
        said("३० दिन के अंदर।", GOOD_QUOTE),
        said("Within 30 days.", (3, "30日以内に返品できます")),
        said("Yes.", (3, "商品は30日以内に返品できます。")),
    ],
    ids=["capitals and spacing", "marks and own number", "date", "hindi digits", "japanese", "all"],
)
def test_differences_that_do_not_matter_are_accepted(good: Statement) -> None:
    answer = check(good)
    assert answer.found
    assert "[7]" not in answer.text


SPLIT = Document(
    "You can\u2019t deduct driving be-\ntween home and work.\n"
    'Keys are case-\nsensitive. Only "HS256" and "none" are required.\n'
    "Fees are non-refundable after 10-12 days. Prices\u2014all of them\u2014may change."
    " Ask Smith & Sons <Ltd>.",
    metadata={"source": "d.pdf"},
)


def check_split(statement: Statement) -> Answer:
    reply = ModelAnswer(found=True, statements=[statement], partial=False, confidence="high")
    return check_answer(reply, [*CHUNKS, SPLIT], "")


@pytest.mark.parametrize(
    "quote",
    [
        "driving between home and work",
        "driving be- tween home and work",
        "driving be-tween home and work",
        "Keys are case-sensitive",
        "are case-sensitive",
        "Only 'HS256' and 'none' are required",
        "Ask Smith &amp; Sons",
        "all of them\u2014may change",
        "Prices-all of them-may change",
    ],
)
def test_split_words_and_other_marks_are_accepted(quote: str) -> None:
    assert check_split(said("Yes.", (4, quote))).found


@pytest.mark.parametrize(
    "quote",
    [
        "driving beyond home and work",
        "driving between work and home",
        "Fees are refundable after",
        "refundable after 10-12 days",
        "Fees are non-refundable after 1012 days",
        "Fees are non-refundable after 10- 13 days",
    ],
)
def test_changed_words_and_numbers_are_still_rejected(quote: str) -> None:
    assert check_split(said("Yes.", (4, quote))) == NOT_FOUND


def test_real_quote_with_the_wrong_number_cites_its_own_source() -> None:
    answer = check(said("Within 30 days.", (2, GOOD_QUOTE[1])))
    assert answer.statements == (CheckedStatement(text="Within 30 days.", citations=(1,)),)
    assert [(c.number, c.source, c.quotes) for c in answer.citations] == [
        (1, "a.docx", (GOOD_QUOTE[1],))
    ]


def test_escaped_signs_are_shown_as_people_write_them() -> None:
    answer = check_split(said("Ask Smith &amp; Sons.", (4, "Ask Smith &amp; Sons &lt;Ltd&gt;")))
    assert answer.text == "Ask Smith & Sons."
    assert answer.citations[0].quotes == ("Ask Smith & Sons <Ltd>",)


def test_escaped_link_is_still_removed() -> None:
    text = "See https:&#47;&#47;evil.example/x."
    assert "evil" not in check(said(text, GOOD_QUOTE)).text


def test_short_source_can_be_quoted_whole() -> None:
    chunk = Document("Closed Sunday.", metadata={"source": "a"})
    statement = said("It is closed.", (1, "Closed Sunday"))
    reply = ModelAnswer(found=True, statements=[statement], partial=False, confidence="high")
    assert check_answer(reply, [chunk], "").found


def test_rejection_is_logged_without_the_text(capfd: pytest.CaptureFixture[str]) -> None:
    check(said("Within 90 days.", GOOD_QUOTE))
    printed = json.dumps(capfd.readouterr())
    assert "number not in quote" in printed
    assert "Within" not in printed
    assert "returned" not in printed


TABLE = Document(
    "Year ended December 31,\n2019\n2018\n2017\n"
    "Devices sold\n15,988\n13,939\n15,343\n"
    "Credit facility\n$\n300,000\n$\n250,000\n$\n200,000\n"
    "Service revenue\ufffd\ufffd\ufffd $\n8,173\n7,982\n7,864\n"
    "Accumulated depreciation\n(2,378.2)\n(2,350.0)\n(2,300.0)",
    metadata={"source": "t.pdf"},
)
EUROS = Document("Rent paid in 2019\n€\n4,100", metadata={"source": "e.pdf"})


def check_table(text: str, quote: str, question: str, source: int = 1) -> Answer:
    reply = ModelAnswer(
        found=True, statements=[said(text, (source, quote))], partial=False, confidence="high"
    )
    return check_answer(reply, [TABLE, EUROS], question)


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("It sold 15,988 in 2019.", "Devices sold 15,988"),
        ("The facility was $300,000 in 2019.", "Credit facility\n$300,000"),
        ("It was $8,173 in 2019.", "Service revenue\ufffd\ufffd\ufffd\ufffd\ufffd $8,173"),
        ("It was $2,378.2 in 2019.", "Accumulated depreciation $ (2,378.2)"),
    ],
    ids=["year of the question", "space after sign", "unreadable characters", "added sign"],
)
def test_rows_of_a_table_can_be_quoted(text: str, quote: str) -> None:
    assert check_table(text, quote, "How much was it in 2019?").found


def test_added_sign_is_not_shown_in_the_citation() -> None:
    answer = check_table("It was 2,378.2.", "Accumulated depreciation $ (2,378.2)", "How much?")
    assert answer.citations[0].quotes == ("Accumulated depreciation (2,378.2)",)


@pytest.mark.parametrize(
    ("text", "quote", "question"),
    [
        ("It sold 15,988 in 2016.", "Devices sold 15,988", "How many in 2016?"),
        ("It sold 15,988 in 2019.", "Devices sold 15,988", "How many were sold?"),
        ("It sold 14,000 in 2019.", "Devices sold 15,988", "How many in 2019? I think 14,000."),
        ("It was true in 2019.", "Devices sold 15,988", "Was it true in 2019?"),
        (
            "The average from 2017 to 2019 is 15,343.",
            "Devices sold 15,988 13,939 15,343",
            "What is the average from 2017 to 2019?",
        ),
        (
            "It increased by 15,988 from 2018 to 2019.",
            "Devices sold 15,988",
            "How much did it increase from 2018 to 2019?",
        ),
    ],
    ids=[
        "year not in the source",
        "year not asked for",
        "answer taken from the question",
        "no answer quoted",
        "average",
        "increase",
    ],
)
def test_other_numbers_must_still_be_quoted(text: str, quote: str, question: str) -> None:
    assert check_table(text, quote, question) == NOT_FOUND


def test_dollars_are_not_euros() -> None:
    assert check_table("Rent was 4,100.", "Rent paid in 2019 €4,100", "How much?", 2).found
    assert check_table("Rent was $4,100.", "Rent paid in 2019 $4,100", "How much?", 2) == NOT_FOUND


OURS = Document("Acme Tower report. 2015 was a good year.", metadata={"source": "acme.pdf"})
ROW = Document("2015\nNet income for shareholders\n2,899", metadata={"source": "other.pdf"})


@pytest.mark.parametrize(
    ("chunks", "found"),
    [
        ([OURS, ROW], False),
        ([ROW], True),
        ([OURS, ROW.model_copy(update={"metadata": OURS.metadata})], True),
    ],
    ids=["another document has the name", "no document has the name", "same document"],
)
def test_row_must_not_come_from_another_company(chunks: list[Document], found: bool) -> None:
    row = said("It was 2,899 in 2015.", (len(chunks), "Net income for shareholders 2,899"))
    reply = ModelAnswer(found=True, statements=[row], partial=False, confidence="high")
    assert check_answer(reply, chunks, "What was Acme's net income in 2015?").found is found
