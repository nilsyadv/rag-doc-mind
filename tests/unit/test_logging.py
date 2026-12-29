import json

import pytest
import structlog

from docmind.logging import REDACTED, add_time, configure_logging, get_logger, step, track


def test_writes_json_to_stderr_only(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    get_logger("docmind.test").info("ingest_done", chunks=3)
    captured = capsys.readouterr()
    line = json.loads(captured.err)
    assert captured.out == ""
    assert (line["event"], line["level"], line["chunks"]) == ("ingest_done", "info", 3)
    assert line["module"] == "docmind.test"


def test_level_filters_lower_messages(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING")
    log = get_logger("docmind.test")
    log.info("hidden")
    log.warning("shown")
    assert [json.loads(line)["event"] for line in capsys.readouterr().err.splitlines()] == ["shown"]


def test_logger_created_before_configure_uses_new_settings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = get_logger("docmind.test")
    configure_logging("ERROR")
    log.info("hidden")
    assert capsys.readouterr().err == ""


def test_bound_context_appears_on_each_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    structlog.contextvars.bind_contextvars(track_id="abc")
    get_logger("docmind.test").info("ask_done")
    assert json.loads(capsys.readouterr().err)["track_id"] == "abc"


@pytest.mark.parametrize(
    "field", ["question", "text", "api_key", "Authorization", "qdrant_api_key"]
)
def test_sensitive_fields_are_redacted(capsys: pytest.CaptureFixture[str], field: str) -> None:
    configure_logging()
    get_logger("docmind.test").info("event", **{field: "private"})
    output = capsys.readouterr().err
    assert "private" not in output
    assert json.loads(output)[field] == REDACTED


def test_steps_are_timed_and_repeats_are_added(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("DEBUG")
    with track("abc") as times:
        with step("search") as result:
            result["passages"] = 3
        with pytest.raises(ValueError, match="broken"), step("save"):
            raise ValueError("broken")
        add_time("model_read", 5)
        add_time("model_read", 7)
    add_time("model_read", 100)  # outside a request
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    events = [line["event"] for line in lines]
    assert events == ["search_started", "search_done", "save_started", "save_failed"]
    assert lines[1]["passages"] == 3
    assert {line["track_id"] for line in lines} == {"abc"}
    assert set(times) == {"search", "save", "model_read"}
    assert times["model_read"] == 12


def test_steps_are_hidden_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    with step("search"):
        pass
    assert capsys.readouterr().err == ""
