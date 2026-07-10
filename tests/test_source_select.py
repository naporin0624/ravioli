from collections.abc import Sequence

from ravioli.core.capture import SyphonServerInfo
from ravioli.source_select import (
    NoSourcesAvailable,
    SelectionCancelled,
    SourceSelected,
    StdinNotInteractive,
    select_source,
)

FAKE_SERVERS: list[SyphonServerInfo] = [
    SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS"),
    SyphonServerInfo(index=1, uuid="u1", name="Cam", app_name="gemelli"),
]


def test_non_tty_returns_not_interactive_without_listing() -> None:
    def must_not_be_called() -> list[SyphonServerInfo]:
        raise AssertionError("list_servers_fn must not be called when stdin is not a TTY")

    result = select_source(
        stdin_is_tty=False, list_servers_fn=must_not_be_called, prompt=lambda servers: "Main"
    )
    assert result == StdinNotInteractive()


def test_no_servers_returns_no_sources_available() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: [], prompt=lambda servers: "Main"
    )
    assert result == NoSourcesAvailable()


def test_prompt_choice_returns_source_selected_with_name() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=lambda servers: "Cam"
    )
    assert result == SourceSelected(name="Cam")


def test_cancel_returns_selection_cancelled() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=lambda servers: None
    )
    assert result == SelectionCancelled()


def test_prompt_receives_listed_servers() -> None:
    seen: list[SyphonServerInfo] = []

    def recording_prompt(servers: Sequence[SyphonServerInfo]) -> str | None:
        seen.extend(servers)
        return "Main"

    select_source(stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=recording_prompt)
    assert list(seen) == FAKE_SERVERS
