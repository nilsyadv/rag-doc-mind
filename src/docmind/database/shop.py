"""A made-up shop to ask questions about, in SQLite. Opened read-only.

Another database would change this file and the SQL in queries.py.
"""

import random
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import date, timedelta
from pathlib import Path

from docmind.config import Settings
from docmind.errors import StorageError

# Two, so that a mix-up between clients would show.
SAMPLE_CLIENTS = ("shop-a", "shop-b")
MAX_ROWS = 50
_TIMEOUT_S = 2
_FIRST_DAY = date(2026, 1, 1)
_DAYS = 362

_TABLES = """
CREATE TABLE customers (
    client TEXT NOT NULL,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    joined_on TEXT NOT NULL,
    PRIMARY KEY (client, name)
) STRICT;
CREATE TABLE products (
    client TEXT NOT NULL,
    name TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    stock INTEGER NOT NULL,
    reorder_level INTEGER NOT NULL,
    PRIMARY KEY (client, name)
) STRICT;
CREATE TABLE orders (
    client TEXT NOT NULL,
    -- Both clients have an order 1001.
    number INTEGER NOT NULL,
    customer TEXT NOT NULL,
    product TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    amount_cents INTEGER NOT NULL,
    ordered_on TEXT NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (client, number)
) STRICT;
"""

_CUSTOMERS = {
    "shop-a": ("Blue Cafe", "Harbor Books", "Northwind Hotel", "Maple School", "Sunrise Bakery"),
    "shop-b": ("Blue Cafe", "Pine Dental", "Riverside Gym", "Oak Law Office", "Lantern Theatre"),
}
_CITIES = ("Oslo", "Lisbon", "Dublin", "Vienna")
_PRODUCTS = {
    "shop-a": (("Desk Lamp", 3900), ("Office Chair", 12900), ("Coffee Mug", 850)),
    "shop-b": (("Desk Lamp", 4100), ("Whiteboard", 8900), ("Paper Shredder", 11500)),
}
_STATUSES = ("open", "shipped", "delivered", "delivered", "delivered", "cancelled")

type Row = dict[str, str | int | None]


class Shop:
    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self, sql: str, values: Mapping[str, object]) -> list[Row]:
        """At most MAX_ROWS + 1 rows, so that the caller can see that there are more."""
        with self._open() as db:
            return db.execute(sql, values).fetchmany(MAX_ROWS + 1)

    def names(self, client: str) -> dict[str, set[str]]:
        """What people may call things in a question, by kind."""
        with self._open() as db:
            return {
                kind: {row["name"] for row in db.execute(sql, {"client": client})}
                for kind, sql in _NAMES.items()
            }

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        try:
            address = f"{self._path.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(address, uri=True)) as db:
                db.row_factory = _as_row
                end = time.monotonic() + _TIMEOUT_S
                # A true result stops the query.
                db.set_progress_handler(lambda: time.monotonic() > end, 10_000)
                yield db
        except sqlite3.Error as err:
            raise StorageError("cannot read the database") from err


_NAMES = {
    "customer": "SELECT name FROM customers WHERE client = :client",
    "city": "SELECT DISTINCT city AS name FROM customers WHERE client = :client",
    "product": "SELECT name FROM products WHERE client = :client",
    "status": "SELECT DISTINCT status AS name FROM orders WHERE client = :client",
}


def open_shop(settings: Settings) -> Shop:
    """Creates the made-up data on first use."""
    path = settings.data_dir / "shop.db"
    if not path.exists():
        create_sample(path)
    return Shop(path)


def create_sample(path: Path) -> None:
    """Always the same data, so that test questions have fixed answers."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Under another name first, so that a stopped run leaves no half database.
        unfinished = path.with_suffix(".new")
        unfinished.unlink(missing_ok=True)
        with closing(sqlite3.connect(unfinished)) as db, db:
            db.executescript(_TABLES)
            for client in SAMPLE_CLIENTS:
                _fill(db, client)
        unfinished.replace(path)
    except (OSError, sqlite3.Error) as err:
        raise StorageError("cannot create the sample database") from err


def _fill(db: sqlite3.Connection, client: str) -> None:
    pick = random.Random(client)  # noqa: S311  # made-up data, not a secret
    joined = {name: pick.randrange(0, 200) for name in _CUSTOMERS[client]}
    db.executemany(
        "INSERT INTO customers VALUES (?, ?, ?, ?)",
        [(client, name, pick.choice(_CITIES), _day(day)) for name, day in joined.items()],
    )
    db.executemany(
        "INSERT INTO products VALUES (?, ?, ?, ?, ?)",
        [
            (client, name, price, stock, 20)
            for (name, price), stock in zip(_PRODUCTS[client], (8, 45, 14), strict=True)
        ],
    )
    orders = []
    for name, first in joined.items():
        for _ in range(20):
            product, price = pick.choice(_PRODUCTS[client])
            quantity = pick.randint(1, 12)
            day = pick.randrange(first, _DAYS)
            orders.append((day, name, product, quantity, quantity * price, pick.choice(_STATUSES)))
    db.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (client, number, name, product, quantity, amount, _day(day), status)
            for number, (day, name, product, quantity, amount, status) in enumerate(
                sorted(orders), start=1001
            )
        ],
    )


def _day(days: int) -> str:
    return (_FIRST_DAY + timedelta(days=days)).isoformat()


def _as_row(cursor: sqlite3.Cursor, row: tuple[str | int | None, ...]) -> Row:
    return {column[0]: value for column, value in zip(cursor.description, row, strict=True)}
