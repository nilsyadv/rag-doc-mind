from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from docmind.accounts import Accounts, Limits
from docmind.domain import Role
from docmind.errors import StorageError, TooManyQuestionsError


def test_accounts_are_kept_after_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "new" / "accounts.db"
    Accounts(path).add_client("acme")
    Accounts(path).add_user("acme", "asha", Role.EDITOR)
    login = Accounts(path).find_login("acme", "asha")
    assert login and login.role is Role.EDITOR


def test_same_user_name_in_two_clients_is_two_people(tmp_path: Path) -> None:
    accounts = Accounts(tmp_path / "accounts.db")
    for client in ("acme", "globex"):
        accounts.add_client(client)
        accounts.add_user(client, "asha", Role.READER)
    untouched = accounts.find_login("globex", "asha")
    accounts.change_user("acme", "asha", Role.ADMIN)
    accounts.cancel_tokens("acme", "asha")
    assert accounts.find_login("globex", "asha") == untouched
    accounts.change_user("acme", "asha", active=False)
    assert accounts.find_login("acme", "asha") is None
    assert accounts.find_login("globex", "asha") == untouched


def test_many_threads_lose_no_change(tmp_path: Path) -> None:
    accounts = Accounts(tmp_path / "accounts.db")
    accounts.add_client("acme")
    accounts.add_user("acme", "asha", Role.READER)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: accounts.cancel_tokens("acme", "asha"), range(40)))
    login = accounts.find_login("acme", "asha")
    assert login and login.token_version == 41


def test_unusable_file_is_a_storage_error(tmp_path: Path) -> None:
    path = tmp_path / "accounts.db"
    path.write_text("this is not a database, and is long enough to be seen as one" * 20)
    with pytest.raises(StorageError):
        Accounts(path)


class Clock:
    time = 1_000_000.0

    def __call__(self) -> float:
        return self.time


def limited(tmp_path: Path, clock: Clock, **limits: int) -> Accounts:
    accounts = Accounts(tmp_path / "accounts.db", Limits(**limits), clock)
    for client in ("acme", "globex"):
        accounts.add_client(client)
    return accounts


def wait_of(accounts: Accounts, client: str = "acme") -> int:
    """0 if the question was accepted."""
    try:
        accounts.count_question(client)
    except TooManyQuestionsError as err:
        return err.retry_after_s
    return 0


def test_minute_limit_makes_room_as_questions_get_old(tmp_path: Path) -> None:
    clock = Clock()
    accounts = limited(tmp_path, clock, questions_per_minute=2)
    assert wait_of(accounts) == 0
    clock.time += 20
    assert wait_of(accounts) == 0
    assert wait_of(accounts) == 40
    assert wait_of(accounts, "globex") == 0
    # Refused questions were not counted, so there is room after exactly the time given.
    clock.time += 39.5
    assert wait_of(accounts) == 1
    clock.time += 0.5
    assert wait_of(accounts) == 0
    assert wait_of(accounts) == 20


def test_day_limit_is_the_last_24_hours(tmp_path: Path) -> None:
    clock = Clock()
    accounts = limited(tmp_path, clock, questions_per_minute=2, questions_per_day=3)
    for _ in range(3):
        assert wait_of(accounts) == 0
        clock.time += 3600
    assert wait_of(accounts) == 21 * 3600
    assert accounts.questions_asked("acme") == (0, 3)
    # Kept in the file, so a restart does not give new questions.
    again = Accounts(tmp_path / "accounts.db", Limits(questions_per_day=3), clock)
    assert wait_of(again) == 21 * 3600
    clock.time += 21 * 3600
    assert wait_of(again) == 0
    assert again.questions_asked("acme") == (1, 3)


def test_questions_at_once_cannot_pass_the_limit(tmp_path: Path) -> None:
    accounts = limited(tmp_path, Clock(), questions_per_minute=5)
    with ThreadPoolExecutor(16) as pool:
        waits = list(pool.map(lambda _: wait_of(accounts), range(60)))
    assert waits.count(0) == 5
    assert accounts.questions_asked("acme") == (5, 5)


def test_a_client_can_have_its_own_limits(tmp_path: Path) -> None:
    accounts = limited(tmp_path, Clock(), questions_per_minute=2, documents=7)
    accounts.change_limits("acme", {"questions_per_minute": 1})
    assert accounts.limits("acme") == Limits(questions_per_minute=1, documents=7)
    assert accounts.limits("globex") == Limits(questions_per_minute=2, documents=7)
    accounts.change_limits("acme", {"documents": 3})
    assert accounts.limits("acme") == Limits(questions_per_minute=1, documents=3)
    accounts.change_limits("acme", {"questions_per_minute": None})
    assert accounts.limits("acme") == Limits(questions_per_minute=2, documents=3)
    with pytest.raises(ValueError, match="unknown"):
        accounts.change_limits("acme", {"client = 'x' --": 1})


def test_old_lines_of_the_record_are_deleted(tmp_path: Path) -> None:
    clock = Clock()
    accounts = Accounts(tmp_path / "accounts.db", clock=clock, record_days=2)
    accounts.start_action("acme", "asha", Role.EDITOR, "first").finish(204)
    clock.time += 24 * 3600
    accounts.start_action("acme", "asha", Role.EDITOR, "second", "x" * 1000)
    clock.time += 24 * 3600
    accounts.start_action("acme", "asha", Role.EDITOR, "third")
    kept = accounts.recorded(10)
    assert [line.action for line in kept] == ["third", "second"]
    # Not finished, for example because the server stopped.
    assert kept[1].status is None
    assert kept[1].target == "x" * 300
