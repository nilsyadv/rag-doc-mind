from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from docmind.accounts import Accounts
from docmind.domain import Role
from docmind.errors import StorageError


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
