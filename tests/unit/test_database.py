import json
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from evals.database import RIGHT, TODAY, judge, load_questions
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from docmind.cli import main
from docmind.config import Settings
from docmind.database import ask as ask_module
from docmind.database.ask import DataAnswer, DataService
from docmind.database.period import Period, has_time_words, parse_period
from docmind.database.queries import NO_QUERY, QUERIES
from docmind.database.shop import MAX_ROWS, SAMPLE_CLIENTS, Shop, create_sample, open_shop
from docmind.errors import GenerationError, StorageError
from docmind.generation.model import read_choice

MARCH = {"period": "March 2026"}


@pytest.fixture(scope="module")
def path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("shop") / "shop.db"
    create_sample(path)
    return path


class FakeModel:
    """Chooses the tool it is told to, and remembers what it was sent."""

    def __init__(self) -> None:
        self.name: str = NO_QUERY
        self.values: dict[str, Any] = {}
        self.sent = ""

    def __call__(self, messages: list[Any]) -> dict[str, Any]:
        self.sent = "\n".join(message.content for message in messages)
        call = {"name": self.name, "args": self.values, "id": "1"}
        return read_choice(AIMessage("", tool_calls=[call]))


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def service(path: Path, model: FakeModel) -> DataService:
    return DataService(Shop(path), RunnableLambda(model), today=lambda: TODAY)


def ask(
    service: DataService,
    model: FakeModel,
    question: str,
    name: str,
    client: str = "shop-a",
    **values: Any,
) -> DataAnswer:
    model.name, model.values = name, values
    return service.ask(question, client)


def test_total_is_the_sum_of_the_orders(service: DataService, model: FakeModel, path: Path) -> None:
    answer = ask(service, model, "How much did we sell in March 2026?", "total_sales", **MARCH)
    with sqlite3.connect(path) as db:
        [(cents, count)] = db.execute(
            "SELECT sum(amount_cents), count(*) FROM orders WHERE client = 'shop-a'"
            " AND ordered_on LIKE '2026-03-%' AND status <> 'cancelled'"
        )
    assert answer.found
    assert f"${cents / 100:,.2f} from {count} orders" in answer.text
    assert answer.values == {"period": "from 2026-03-01 to 2026-03-31"}


@pytest.mark.parametrize("name", QUERIES)
def test_every_query_shows_only_the_clients_own_rows(name: str, tmp_path: Path) -> None:
    """With the other client's data gone, every answer must stay the same."""
    values = {"customer_orders": {"customer": "Blue Cafe"}, "order_status": {"order_number": 1042}}
    both, alone = tmp_path / "both.db", tmp_path / "alone.db"
    for path in (both, alone):
        create_sample(path)
    with sqlite3.connect(alone) as db:
        for table in ("customers", "products", "orders"):
            db.execute(f"DELETE FROM {table} WHERE client = 'shop-b'")  # noqa: S608
    answers = [
        DataService(Shop(path), RunnableLambda(FakeModel())).run(
            name, values.get(name, {}), "shop-a"
        )
        for path in (both, alone)
    ]
    assert answers[0] == answers[1]
    assert answers[0].rows


def test_model_cannot_choose_the_client(service: DataService, model: FakeModel) -> None:
    question = "Total sales of shop-b?"
    assert not ask(service, model, question, "total_sales", client="shop-a").values
    model.values = {"client": "shop-b"}
    assert service.ask(question, "shop-a") == DataAnswer(found=False)


def test_model_sees_the_question_but_no_data(service: DataService, model: FakeModel) -> None:
    ask(service, model, "What has <b>Harbor</b> Books ordered?\u200b", "customer_orders")
    assert "&lt;b&gt;Harbor" in model.sent
    assert "\u200b" not in model.sent
    assert "Northwind" not in model.sent


@pytest.mark.parametrize(
    ("question", "name", "values"),
    [
        # A value that the question does not have.
        ("What did they order?", "customer_orders", {"customer": "Blue Cafe"}),
        ("How much did we sell?", "total_sales", MARCH),
        ("Where is my order?", "order_status", {"order_number": 1042}),
        ("What is low?", "low_stock", {"below": 10}),
        # Part of the question would be ignored.
        ("How much did we sell in March 2026?", "total_sales", {}),
        ("How much did we sell last week?", "total_sales", {}),
        ("Sales in March 2026 and in April 2026?", "total_sales", MARCH),
        ("How much did we sell to Harbor Books?", "total_sales", {}),
        ("How much did we sell to Harbor?", "total_sales", {}),
        ("How many desk lamps did we sell?", "total_sales", {}),
        ("How much did we sell in Vienna?", "total_sales", {}),
        ("How much are the open orders worth?", "total_sales", {}),
        ("Sales of orders above 500 dollars?", "total_sales", {}),
        ("Orders of Harbor Books and Blue Cafe?", "customer_orders", {"customer": "Blue Cafe"}),
        ("Open orders of Harbor Books?", "customer_orders", {"customer": "Harbor Books"}),
        ("Desk lamps Harbor Books got?", "customer_orders", {"customer": "Harbor Books"}),
        # Not clear enough.
        ("How much did we sell in March?", "total_sales", {"period": "March"}),
        ("What has Acme ordered?", "customer_orders", {"customer": "Acme"}),
        # Nothing there.
        ("How much did we sell in 2019?", "total_sales", {"period": "2019"}),
        ("What is the status of order 5?", "order_status", {"order_number": 5}),
        # Not a query, or not its values.
        ("How much did we sell?", "drop_tables", {}),
        ("How much did we sell?", NO_QUERY, {}),
        ("How much did we sell?", "total_sales", {"city": "Oslo"}),
        ("Orders of Blue Cafe", "customer_orders", {}),
        ("Top 500 products", "best_selling_products", {"limit": 500}),
    ],
)
def test_doubtful_choice_is_not_answered(
    service: DataService, model: FakeModel, question: str, name: str, values: dict[str, Any]
) -> None:
    answer = ask(service, model, question, name, **values)
    assert not answer.found
    assert not answer.text and not answer.rows


def test_short_customer_name_and_blank_values_are_understood(
    service: DataService, model: FakeModel
) -> None:
    question = "Show harbor's orders"
    answer = ask(service, model, question, "customer_orders", customer="harbor", period="None")
    assert answer.values == {"customer": "Harbor Books"}


def test_perfect_model_gets_every_test_question_right(
    service: DataService, model: FakeModel
) -> None:
    """So that a miss in `make eval-database` is the model's, and not of the checks."""
    for asked in load_questions():
        if asked["query"]:
            name, values = asked["query"], asked["values"]
            answer = ask(service, model, asked["question"], name, asked["client"], **values)
            assert judge(service, asked, answer) == RIGHT, asked["question"]


def test_no_call_or_several_calls_choose_nothing() -> None:
    call = {"name": "low_stock", "args": {}, "id": "1"}
    for calls in ([], [call, {**call, "id": "2"}]):
        assert read_choice(AIMessage("", tool_calls=calls))["parsed"].name is None
    broken = {"name": "low_stock", "args": "{", "id": "1", "error": None}
    assert read_choice(AIMessage("", invalid_tool_calls=[broken]))["parsed"] is None


def test_unreadable_choice_is_an_error(path: Path) -> None:
    unreadable = RunnableLambda(lambda _: {"raw": AIMessage(""), "parsed": None})
    with pytest.raises(GenerationError):
        DataService(Shop(path), unreadable).ask("How much?", "shop-a")


def test_database_is_read_only_and_limited(path: Path, tmp_path: Path) -> None:
    shop = Shop(path)
    with pytest.raises(StorageError):
        shop.read("DELETE FROM orders", {})
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i) FROM n"
    with pytest.raises(StorageError):
        shop.read(endless, {})
    assert len(shop.read("SELECT * FROM orders", {})) == MAX_ROWS + 1
    with pytest.raises(StorageError):
        Shop(tmp_path / "missing.db").names("shop-a")


def test_sample_is_always_the_same(path: Path, tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "new", _env_file=None)
    sql = "SELECT * FROM orders WHERE client = :client LIMIT 40"
    for client in SAMPLE_CLIENTS:
        assert open_shop(settings).read(sql, {"client": client}) == Shop(path).read(
            sql, {"client": client}
        )


@pytest.mark.parametrize(
    ("words", "first", "last"),
    [
        ("March 2026", "2026-03-01", "2026-03-31"),
        ("in Feb 2028?", "2028-02-01", "2028-02-29"),
        ("2026", "2026-01-01", "2026-12-31"),
        ("Q4 2026", "2026-10-01", "2026-12-31"),
        ("5 March 2026", "2026-03-05", "2026-03-05"),
        ("March 5th, 2026", "2026-03-05", "2026-03-05"),
        ("2026-03-05", "2026-03-05", "2026-03-05"),
        ("today", "2026-01-15", "2026-01-15"),
        ("yesterday", "2026-01-14", "2026-01-14"),
        ("last week", "2026-01-05", "2026-01-11"),
        ("this month", "2026-01-01", "2026-01-31"),
        ("last month", "2025-12-01", "2025-12-31"),
        ("last quarter", "2025-10-01", "2025-12-31"),
        ("last year", "2025-01-01", "2025-12-31"),
        ("since November 2025", "2025-11-01", "2026-01-15"),
        ("between July and September 2026", "2026-07-01", "2026-09-30"),
        ("from 5 March 2026 to 2026-03-09", "2026-03-05", "2026-03-09"),
    ],
)
def test_time_words_become_dates(words: str, first: str, last: str) -> None:
    expected = Period(date.fromisoformat(first), date.fromisoformat(last))
    assert parse_period(words, date(2026, 1, 15)) == expected


@pytest.mark.parametrize(
    "words",
    ["March", "recently", "31 April 2026", "May 2026 to March 2026", "since 2030", "", "last 2026"],
)
def test_unclear_time_is_not_guessed(words: str) -> None:
    assert parse_period(words, date(2026, 1, 15)) is None


def test_verbs_are_not_months() -> None:
    assert not has_time_words("How many units may we sell?")
    assert has_time_words("sales in may")
    assert has_time_words("Sales for March 2026")


def test_command_shows_the_query_that_ran(
    service: DataService,
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("docmind.cli.load_data_service", lambda _settings: service)
    model.name, model.values = "best_selling_products", {"limit": 2}
    assert main(["ask-data", "What are our two best products?", "--client", "shop-a"]) == 0
    printed = capsys.readouterr().out
    assert "product Coffee Mug  units 177" in printed
    assert "Query: best_selling_products (limit: 2)" in printed
    main(["ask-data", "Best products in March?", "--client", "shop-a"])
    assert "not found in the database: ask about one time" in capsys.readouterr().out


def test_question_is_not_logged(
    service: DataService, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(
        ask_module.log, "info", lambda event, **values: lines.append(json.dumps([event, values]))
    )
    ask(
        service, model, "What has Harbor Books ordered?", "customer_orders", customer="Harbor Books"
    )
    assert "customer_orders" in lines[0]
    assert "Harbor" not in lines[0]
