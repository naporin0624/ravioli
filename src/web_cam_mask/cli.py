from typing import Annotated

import typer

from web_cam_mask import camera
from web_cam_mask.gui import launch_gui

app = typer.Typer(add_completion=False)


def _print_webcam_list() -> None:
    webcams = camera.list_webcams()
    if not webcams:
        typer.echo("No webcams found.")
        return
    for info in webcams:
        typer.echo(camera.format_webcam_line(info))


@app.command()
def main(
    camera_id: Annotated[int | None, typer.Argument(help="Index of the webcam to open.")] = None,
    web_cam_list: Annotated[
        bool, typer.Option("--web-cam-list", help="List available webcams and exit.")
    ] = False,
) -> None:
    if web_cam_list:
        _print_webcam_list()
        return
    # Bare invocation opens the GUI on the default camera.
    launch_gui(camera_id if camera_id is not None else 0)
