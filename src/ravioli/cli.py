"""ravioli CLI: webcam listing and the headless mask pipeline."""

import sys
from typing import Annotated, assert_never

import cv2
import typer

from ravioli.core import (
    CameraOpenFailed,
    CameraSource,
    PersonSegmenter,
    PipelineConfig,
    format_webcam_line,
    list_webcams,
    open_camera,
    release_source,
    run_pipeline,
)
from ravioli.core.effects.polytrace import (
    DEFAULT_BANDS,
    DEFAULT_EFFECT_FPS,
    DEFAULT_LFO_DEPTH,
    DEFAULT_LFO_RATE,
    DEFAULT_MODE,
    DEFAULT_SEED,
    DEFAULT_SEED_SOURCE,
    DEFAULT_SHADE,
    DEFAULT_SMOOTH,
    DEFAULT_SPREAD,
    DEFAULT_TOLERANCE,
    DEFAULT_WORKING_WIDTH,
    Mode,
    PolytraceParams,
    SeedSource,
)
from ravioli.core.frames import Rotation
from ravioli.core.pipeline import DEFAULT_MASK_DILATE_PX, DEFAULT_RENDER_FPS
from ravioli.core.sink import (
    SpoutSink,
    SyphonSink,
    UnsupportedPlatform,
    create_sink,
)
from ravioli.webcam_select import (
    CameraSelected,
    NoWebcamsAvailable,
    SelectionCancelled,
    StdinNotInteractive,
    questionary_prompt,
    select_webcam,
)

app = typer.Typer(add_completion=False)

DEFAULT_SERVER_NAME = "ravioli"
DEFAULT_CAMERA_FPS_REQUEST = 60.0  # ストレッチ目標。カメラ非対応なら黙って既定 fps


def parse_rotation(value: int) -> Rotation:
    """CLI 境界で int を Rotation に狭める。不正値は typer の usage error (exit 2)。"""
    match value:
        case 0 | 90 | 180 | 270:
            return value
        case _:
            raise typer.BadParameter(f"{value} is not one of 0, 90, 180, 270")


def _print_webcam_list() -> None:
    webcams = list_webcams()
    if not webcams:
        typer.echo("No webcams found.")
        return
    for info in webcams:
        typer.echo(format_webcam_line(info))


def _log_actual_camera_fps(source: CameraSource, requested_fps: float) -> None:
    """`CaptureDevice` Protocol に `get` は無いため、実 cv2.VideoCapture にのみ narrow してログ。"""
    if isinstance(source.capture, cv2.VideoCapture):
        actual_fps = source.capture.get(cv2.CAP_PROP_FPS)
        typer.echo(f"camera fps: {actual_fps:.0f} (requested {requested_fps:.0f})")


def _run_headless(config: PipelineConfig, camera_fps: float) -> int:
    """実 I/O(カメラ / Syphon / YOLO)を構築して run_pipeline を回す。解放もここが持つ。"""
    opened = open_camera(config.camera_index, fps_request=camera_fps)
    match opened:
        case CameraOpenFailed(index=index):
            typer.echo(f"failed to open camera {index}", err=True)
            return 1
        case CameraSource() as source:
            pass
        case _ as unreachable:
            assert_never(unreachable)
    try:
        _log_actual_camera_fps(source, camera_fps)
        sink_result = create_sink(config.server_name, platform=sys.platform)
        match sink_result:
            case UnsupportedPlatform(platform=platform):
                typer.echo(f"unsupported platform: {platform}", err=True)
                return 1
            case SyphonSink() | SpoutSink() as sink:
                pass
            case _ as unreachable:
                assert_never(unreachable)
        try:
            segmenter = PersonSegmenter() if config.gate_to_persons else None
            return run_pipeline(config, source, sink, segmenter)
        finally:
            sink.close()
    finally:
        release_source(source)


@app.command()
def main(
    camera_id: Annotated[int | None, typer.Argument(help="Index of the webcam to open.")] = None,
    web_cam_list: Annotated[
        bool, typer.Option("--web-cam-list", help="List available webcams and exit.")
    ] = False,
    mode: Annotated[Mode, typer.Option(help="Shard coloring: fill / wire / video.")] = DEFAULT_MODE,
    bands: Annotated[int, typer.Option(help="Luminance band count (1-8).")] = DEFAULT_BANDS,
    spread: Annotated[float, typer.Option(help="Threshold spread (0-2).")] = DEFAULT_SPREAD,
    tolerance: Annotated[float, typer.Option(help="Contour simplify px.")] = DEFAULT_TOLERANCE,
    working_width: Annotated[
        int, typer.Option(help="Analysis width in px.")
    ] = DEFAULT_WORKING_WIDTH,
    lfo_rate: Annotated[
        float, typer.Option(min=0.0, help="Threshold LFO rate in Hz.")
    ] = DEFAULT_LFO_RATE,
    lfo_depth: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Threshold LFO depth (0 = no pulsing).")
    ] = DEFAULT_LFO_DEPTH,
    smooth: Annotated[
        float,
        typer.Option(min=0.0, max=0.95, help="Temporal luminance smoothing (0 = off)."),
    ] = DEFAULT_SMOOTH,
    effect_fps: Annotated[
        float,
        typer.Option(min=0.0, help="Shard rebuild rate in Hz (0 = every render tick)."),
    ] = DEFAULT_EFFECT_FPS,
    seed_source: Annotated[
        SeedSource,
        typer.Option(
            help="Seed derivation: index = legacy (colors reshuffle as triangles change) / "
            "position = stable colors by location."
        ),
    ] = DEFAULT_SEED_SOURCE,
    seed: Annotated[
        int, typer.Option(help="Global pattern seed for shard brightness layout.")
    ] = DEFAULT_SEED,
    shade: Annotated[
        float,
        typer.Option(min=0.0, max=1.0, help="Per-shard brightness variation (0 = uniform)."),
    ] = DEFAULT_SHADE,
    gate: Annotated[
        bool, typer.Option("--gate/--no-gate", help="Mask detected persons only / whole frame.")
    ] = True,
    dilate: Annotated[
        int, typer.Option(help="Mask dilation radius in working px (safety margin).")
    ] = DEFAULT_MASK_DILATE_PX,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = DEFAULT_SERVER_NAME,
    camera_fps: Annotated[
        float, typer.Option(help="Requested camera fps (best effort).")
    ] = DEFAULT_CAMERA_FPS_REQUEST,
    render_fps: Annotated[
        float,
        typer.Option(min=1.0, help="Fixed render-loop tick rate, decoupled from camera fps."),
    ] = DEFAULT_RENDER_FPS,
    rotate: Annotated[
        int,
        typer.Option(help="Clockwise camera rotation in degrees: 0, 90, 180, or 270."),
    ] = 0,
) -> None:
    """Run the person-masking pipeline headless, publishing to Syphon until Ctrl+C."""
    if web_cam_list:
        _print_webcam_list()
        return
    if camera_id is None:
        selection = select_webcam(
            stdin_is_tty=sys.stdin.isatty(),
            list_webcams_fn=list_webcams,
            prompt=questionary_prompt,
        )
        match selection:
            case StdinNotInteractive():
                typer.echo(
                    "no camera_id given and stdin is not a terminal; "
                    "pass a camera index (see --web-cam-list)",
                    err=True,
                )
                raise typer.Exit(code=1)
            case NoWebcamsAvailable():
                typer.echo("No webcams found.", err=True)
                raise typer.Exit(code=1)
            case SelectionCancelled():
                typer.echo("cancelled")
                raise typer.Exit(code=130)
            case CameraSelected(index=selected_index):
                resolved_camera_index = selected_index
            case _ as unreachable:
                assert_never(unreachable)
    else:
        resolved_camera_index = camera_id
    rotation = parse_rotation(rotate)
    params = PolytraceParams(
        bands=bands,
        spread=spread,
        lfo_rate=lfo_rate,
        lfo_depth=lfo_depth,
        tolerance=tolerance,
        mode=mode,
        working_width=working_width,
        smooth=smooth,
        effect_fps=effect_fps,
        seed_source=seed_source,
        seed=seed,
        shade=shade,
    )
    config = PipelineConfig(
        camera_index=resolved_camera_index,
        server_name=server_name,
        params=params,
        gate_to_persons=gate,
        mask_dilate_px=dilate,
        render_fps=render_fps,
        rotation=rotation,
    )
    raise typer.Exit(code=_run_headless(config, camera_fps))
