"""ravioli CLI: Syphon source listing and the headless mask pipeline."""

import sys
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, assert_never

import typer

from ravioli.core import (
    PersonSegmenter,
    PipelineConfig,
    SegDevice,
    SyphonNotFound,
    SyphonSource,
    UnsupportedPlatform,
    format_source_line,
    list_syphon_servers,
    open_syphon_source,
    release_source,
    resolve_seg_device,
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
    create_sink,
)
from ravioli.source_select import (
    NoSourcesAvailable,
    SelectionCancelled,
    SourceSelected,
    StdinNotInteractive,
    questionary_prompt,
    select_source,
)

app = typer.Typer(add_completion=False)

DEFAULT_SERVER_NAME = "ravioli"


class DeviceOption(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"


DEFAULT_DEVICE_OPTION = DeviceOption.AUTO


@dataclass(frozen=True)
class DeviceReady:
    device: SegDevice


@dataclass(frozen=True)
class DeviceUnavailable:
    requested: DeviceOption


DeviceResolution = DeviceReady | DeviceUnavailable


def resolve_cli_device(option: DeviceOption) -> DeviceResolution:
    """auto は自動解決に委ね、mps 明示指定は不可なら黙って CPU に落とさずエラーにする。"""
    match option:
        case DeviceOption.AUTO:
            return DeviceReady(device=resolve_seg_device())
        case DeviceOption.CPU:
            return DeviceReady(device="cpu")
        case DeviceOption.MPS:
            if resolve_seg_device() != "mps":
                return DeviceUnavailable(requested=option)
            return DeviceReady(device="mps")
        case _ as unreachable:
            assert_never(unreachable)


def parse_rotation(value: int) -> Rotation:
    """CLI 境界で int を Rotation に狭める。不正値は typer の usage error (exit 2)。"""
    match value:
        case 0 | 90 | 180 | 270:
            return value
        case _:
            raise typer.BadParameter(f"{value} is not one of 0, 90, 180, 270")


def _print_source_list() -> None:
    servers = list_syphon_servers()
    if len(servers) == 0:
        typer.echo("No Syphon sources found.")
        return
    for info in servers:
        typer.echo(format_source_line(info))


def _run_headless(config: PipelineConfig) -> int:
    """実 I/O(Syphon 受信 / Syphon 送信 / YOLO)を構築して run_pipeline を回す。"""
    opened = open_syphon_source(config.source_name)
    match opened:
        case SyphonNotFound(name=name):
            typer.echo(f"Syphon source not found: {name}", err=True)
            return 1
        case SyphonSource() as source:
            pass
        case _ as unreachable:
            assert_never(unreachable)
    try:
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
            segmenter = (
                PersonSegmenter(device=config.seg_device) if config.gate_to_persons else None
            )
            return run_pipeline(config, source, sink, segmenter)
        finally:
            sink.close()
    finally:
        release_source(source)


@app.command()
def main(
    source: Annotated[
        str | None, typer.Argument(help="Name of the Syphon source to receive.")
    ] = None,
    source_list: Annotated[
        bool, typer.Option("--source-list", help="List available Syphon sources and exit.")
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
    render_fps: Annotated[
        float,
        typer.Option(min=1.0, help="Fixed render-loop tick rate, decoupled from camera fps."),
    ] = DEFAULT_RENDER_FPS,
    rotate: Annotated[
        int,
        typer.Option(help="Clockwise camera rotation in degrees: 0, 90, 180, or 270."),
    ] = 0,
    device: Annotated[
        DeviceOption,
        typer.Option(help="Segmentation inference device: auto / cpu / mps."),
    ] = DEFAULT_DEVICE_OPTION,
) -> None:
    """Run the person-masking pipeline headless, receiving from a Syphon source and
    publishing to Syphon until Ctrl+C.
    """
    if source_list:
        _print_source_list()
        return
    if source is None:
        selection = select_source(
            stdin_is_tty=sys.stdin.isatty(),
            list_servers_fn=list_syphon_servers,
            prompt=questionary_prompt,
        )
        match selection:
            case StdinNotInteractive():
                typer.echo(
                    "no source given and stdin is not a terminal; "
                    "pass a Syphon source name (see --source-list)",
                    err=True,
                )
                raise typer.Exit(code=1)
            case NoSourcesAvailable():
                typer.echo("No Syphon sources found.", err=True)
                raise typer.Exit(code=1)
            case SelectionCancelled():
                typer.echo("cancelled")
                raise typer.Exit(code=130)
            case SourceSelected(name=selected_name):
                resolved_source_name = selected_name
            case _ as unreachable:
                assert_never(unreachable)
    else:
        resolved_source_name = source
    rotation = parse_rotation(rotate)
    device_resolution = resolve_cli_device(device)
    match device_resolution:
        case DeviceUnavailable(requested=requested):
            typer.echo(f"requested device not available: {requested.value}", err=True)
            raise typer.Exit(code=1)
        case DeviceReady(device=resolved_device):
            pass
        case _ as unreachable:
            assert_never(unreachable)
    typer.echo(f"seg device: {resolved_device}")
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
        source_name=resolved_source_name,
        server_name=server_name,
        params=params,
        gate_to_persons=gate,
        mask_dilate_px=dilate,
        render_fps=render_fps,
        rotation=rotation,
        seg_device=resolved_device,
    )
    raise typer.Exit(code=_run_headless(config))
