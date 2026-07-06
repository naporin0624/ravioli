"""PoC 1 verifier: list running Syphon servers and check for an expected one."""

import sys
from dataclasses import dataclass
from typing import Annotated, Protocol

import typer
from syphon import SyphonServerDirectory

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class ServerInfo:
    name: str
    app_name: str


class RawServerDescription(Protocol):
    """The slice of the bridged NSDictionary surface this script relies on."""

    def get(self, key: str) -> object: ...


def _description_string(raw_description: RawServerDescription, key: str) -> str:
    value = raw_description.get(key)
    return "" if value is None else str(value)


def running_servers() -> list[ServerInfo]:
    directory = SyphonServerDirectory()
    directory.update_run_loop()
    # syphon-python 0.1.1's `.servers` raises KeyError for servers announced without
    # an icon (e.g. plain Python publishers), so read the raw ObjC directory instead.
    raw_directory = directory._syphonServerDirectoryObjC.sharedDirectory()
    return [
        ServerInfo(
            name=_description_string(raw, "SyphonServerDescriptionNameKey"),
            app_name=_description_string(raw, "SyphonServerDescriptionAppNameKey"),
        )
        for raw in raw_directory.servers()
    ]


@app.command()
def main(
    expect: Annotated[
        str | None,
        typer.Option(help="Exit 0 only if a server with this name or app name is running."),
    ] = None,
) -> None:
    servers = running_servers()

    if len(servers) == 0:
        print("no Syphon servers are running")
    for server in servers:
        print(f"- name={server.name!r} app={server.app_name!r}")

    if expect is None:
        return
    matches = [s for s in servers if expect in (s.name, s.app_name)]
    if len(matches) == 0:
        print(f"error: no Syphon server named {expect!r} found", file=sys.stderr)
        raise typer.Exit(code=1)
    print(f"found expected server {expect!r}")


if __name__ == "__main__":
    app()
