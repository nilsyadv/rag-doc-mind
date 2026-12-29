"""The queries the model can choose from. Each is one tool.

To add one, write its SQL with `client = :client`, and what it shows. The descriptions are sent
to the model, so changing one can change its choices: run `make eval-database` after it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from docmind.database.shop import MAX_ROWS, Row


def _blank_is_none(value: object) -> object:
    """Small models write these instead of leaving a value out."""
    blank = isinstance(value, str) and value.strip().lower() in {"", "none", "null"}
    return None if blank else value


PeriodWords = Annotated[
    str | None,
    BeforeValidator(_blank_is_none),
    Field(
        description="The words of the question that say when, copied exactly, such as "
        "'March 2026' or 'last month'. Leave out if the question names no time."
    ),
]


class _Values(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PeriodValues(_Values):
    period: PeriodWords = None


class BestSellerValues(PeriodValues):
    limit: Annotated[
        int, Field(ge=1, le=20, description="How many products. 1 for 'the best-selling product'.")
    ] = 5


class CustomerValues(PeriodValues):
    customer: str = Field(
        min_length=2, description="The customer's name, copied exactly from the question."
    )


class OrderValues(_Values):
    order_number: int = Field(description="The order's number, from the question.")


class StockValues(_Values):
    below: Annotated[
        int | None,
        BeforeValidator(_blank_is_none),
        Field(description="Only if the question names a number of units."),
    ] = None


@dataclass(frozen=True)
class Query:
    name: str
    description: str
    values: type[BaseModel]
    # Dates come in as :first and :last, which are both NULL for all time.
    sql: str
    # Written by us, so that no model can change a number. Gets the rows and " from ... to ...".
    text: Callable[[list[Row], str], str]
    # Kinds of names that a question may have although they are not values, because the one row
    # answers it. A list would ignore them, for example show all orders and not the open ones.
    shows: frozenset[str] = frozenset()

    def tool(self) -> dict[str, Any]:
        """In the format that every provider's LangChain library accepts."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.values.model_json_schema(),
            },
        }


# For a model that would rather choose a wrong query than none.
NO_QUERY = "no_matching_query"
NO_QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": NO_QUERY,
        "description": "Use this when no other tool answers exactly what the question asks.",
        "parameters": {"type": "object", "properties": {}},
    },
}

_IN_PERIOD = "(:first IS NULL OR ordered_on BETWEEN :first AND :last)"

QUERIES = {
    query.name: query
    for query in (
        Query(
            "total_sales",
            "Total money from all orders of all customers and products, and the number of orders. "
            "Not for one customer, product or city, and not for profit or cost.",
            PeriodValues,
            "SELECT sum(amount_cents) AS amount_cents, count(*) AS orders FROM orders"  # noqa: S608
            f" WHERE client = :client AND status != 'cancelled' AND {_IN_PERIOD}"
            " HAVING count(*) > 0",
            lambda rows, when: (
                f"Total sales{when}: {money(rows[0]['amount_cents'])} from {rows[0]['orders']}"
                " orders of all customers, without cancelled orders."
            ),
        ),
        Query(
            "best_selling_products",
            "The products of which the most units were sold, best first. "
            "Not for the least sold, or for the sales of one named product.",
            BestSellerValues,
            "SELECT product, sum(quantity) AS units FROM orders"  # noqa: S608
            f" WHERE client = :client AND status != 'cancelled' AND {_IN_PERIOD}"
            " GROUP BY product ORDER BY units DESC, product LIMIT :limit",
            lambda _, when: f"Best-selling products by units{when}, without cancelled orders.",
        ),
        Query(
            "customer_orders",
            "All orders of one named customer: products, amounts, dates and status. "
            "Not for only their open orders, or only one product.",
            CustomerValues,
            "SELECT number, ordered_on, product, quantity, amount_cents, status FROM orders"  # noqa: S608
            f" WHERE client = :client AND customer = :customer AND {_IN_PERIOD}"
            " ORDER BY ordered_on DESC, number DESC",
            lambda rows, when: f"Orders of this customer{when}, newest first: {_count(rows)}.",
        ),
        Query(
            "order_status",
            "One order, by its number: status, customer, product, amount and date.",
            OrderValues,
            "SELECT number, status, customer, product, quantity, amount_cents, ordered_on"
            " FROM orders WHERE client = :client AND number = :order_number",
            lambda rows, _: f"Order {rows[0]['number']} is {rows[0]['status']}.",
            frozenset({"status", "customer", "product"}),
        ),
        Query(
            "low_stock",
            "Products that are running out: stock below the reorder level, or below a number.",
            StockValues,
            "SELECT name AS product, stock, reorder_level FROM products"
            " WHERE client = :client AND stock < coalesce(:below, reorder_level)"
            " ORDER BY stock, name",
            lambda _, __: "Products with low stock now.",
        ),
        Query(
            "new_customers",
            "Customers who joined in a period, with their city and date.",
            PeriodValues,
            "SELECT name AS customer, city, joined_on FROM customers WHERE client = :client"
            " AND (:first IS NULL OR joined_on BETWEEN :first AND :last)"
            " ORDER BY joined_on, name",
            lambda rows, when: f"Customers who joined{when}: {_count(rows)}.",
        ),
    )
}


def _count(rows: list[Row]) -> str:
    return str(len(rows)) if len(rows) <= MAX_ROWS else f"more than {MAX_ROWS}"


def money(cents: object) -> str:
    return f"${int(str(cents)) / 100:,.2f}"
