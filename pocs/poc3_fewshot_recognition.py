"""PoC 3: few-shot face recognition — enroll people from ArcFace embeddings, match live faces."""

import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, assert_never

import cv2
import numpy as np
import typer
from cv2.typing import MatLike
from poc1_camera_to_syphon import (
    FPS_REPORT_INTERVAL_S,
    FpsMeter,
    MetalTexture,
    bgr_to_rgba,
    ensure_texture,
    make_run_loop_pump,
    open_camera,
)
from poc2_face_detection import (
    MODEL_PACK_NAME,
    PREFERRED_PROVIDERS,
    DetectedFace,
    face_from_detection,
    label_origin,
)
from pydantic import BaseModel, ValidationError
from syphon import SyphonMetalServer
from syphon.utils.numpy import copy_image_to_mtl_texture

if TYPE_CHECKING:
    from insightface.app import FaceAnalysis

type ColorBGR = tuple[int, int, int]

MATCH_COLOR_BGR: ColorBGR = (0, 255, 0)
UNKNOWN_COLOR_BGR: ColorBGR = (0, 0, 255)
DEFAULT_THRESHOLD = 0.35
DEFAULT_STORE_PATH = Path(__file__).resolve().parent / "poc3_people.json"
ENROLL_SAMPLE_INTERVAL_S = 0.5
MAX_CONSECUTIVE_READ_FAILURES = 30

app = typer.Typer(add_completion=False)


class Person(BaseModel):
    name: str
    embeddings: list[list[float]]


class PeopleStore(BaseModel):
    people: list[Person]


@dataclass(frozen=True)
class StoreLoaded:
    store: PeopleStore


@dataclass(frozen=True)
class StoreMissing:
    path: Path


@dataclass(frozen=True)
class StoreCorrupt:
    path: Path
    detail: str


type StoreLoadResult = StoreLoaded | StoreMissing | StoreCorrupt


def load_store(path: Path) -> StoreLoadResult:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return StoreMissing(path=path)
    try:
        store = PeopleStore.model_validate_json(raw)
    except ValidationError as error:
        return StoreCorrupt(path=path, detail=str(error))
    return StoreLoaded(store=store)


def save_store(path: Path, store: PeopleStore) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(store.model_dump_json(indent=2), encoding="utf-8")


def upsert_person(
    store: PeopleStore, name: str, new_embeddings: Sequence[Sequence[float]]
) -> PeopleStore:
    """Append samples to an existing person, or add a new person at the end."""
    added = [[float(value) for value in embedding] for embedding in new_embeddings]
    people = [person.model_copy(deep=True) for person in store.people]
    for person in people:
        if person.name == name:
            person.embeddings.extend(added)
            return PeopleStore(people=people)
    people.append(Person(name=name, embeddings=added))
    return PeopleStore(people=people)


@dataclass(frozen=True)
class Matched:
    name: str
    similarity: float


@dataclass(frozen=True)
class BelowThreshold:
    nearest_name: str
    nearest_similarity: float


@dataclass(frozen=True)
class NoCandidates:
    pass


type MatchDecision = Matched | BelowThreshold | NoCandidates


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of the angle between two vectors; 0.0 when either vector is all zeros."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def decide_match(embedding: Sequence[float], store: PeopleStore, threshold: float) -> MatchDecision:
    """Best match = max cosine over every enrolled sample of every person."""
    best: tuple[str, float] | None = None
    for person in store.people:
        for sample in person.embeddings:
            similarity = cosine_similarity(embedding, sample)
            if best is None or similarity > best[1]:
                best = (person.name, similarity)
    if best is None:
        return NoCandidates()
    name, similarity = best
    if similarity >= threshold:
        return Matched(name=name, similarity=similarity)
    return BelowThreshold(nearest_name=name, nearest_similarity=similarity)


def decision_label(decision: MatchDecision) -> tuple[str, ColorBGR]:
    match decision:
        case Matched(name=name, similarity=similarity):
            return (f"{name} {similarity:.2f}", MATCH_COLOR_BGR)
        case BelowThreshold(nearest_similarity=nearest_similarity):
            return (f"unknown {nearest_similarity:.2f}", UNKNOWN_COLOR_BGR)
        case NoCandidates():
            return ("unknown", UNKNOWN_COLOR_BGR)
        case _ as unreachable:
            assert_never(unreachable)


@dataclass(frozen=True)
class ObservedFace:
    face: DetectedFace
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class Recognizer:
    analysis: "FaceAnalysis"
    active_providers: tuple[str, ...]


def _build_recognizer(det_size: int, providers: Sequence[str]) -> Recognizer:
    # Imported lazily so the pure helpers above stay importable without insightface.
    from insightface.app import FaceAnalysis

    analysis = FaceAnalysis(
        name=MODEL_PACK_NAME,
        allowed_modules=["detection", "recognition"],
        providers=list(providers),
    )
    analysis.prepare(ctx_id=0, det_size=(det_size, det_size))
    session = analysis.models["detection"].session
    active_providers: tuple[str, ...] = tuple(session.get_providers())
    return Recognizer(analysis=analysis, active_providers=active_providers)


def _warmup_succeeds(recognizer: Recognizer, det_size: int) -> bool:
    """Run one inference on a blank frame; CoreML EP shape bugs only surface at run time."""
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail

    warmup_frame = np.zeros((det_size, det_size, 3), dtype=np.uint8)
    try:
        analyze_faces(recognizer, warmup_frame)
    except OrtFail:
        return False
    return True


def create_recognizer(det_size: int) -> Recognizer:
    recognizer = _build_recognizer(det_size, PREFERRED_PROVIDERS)
    if _warmup_succeeds(recognizer, det_size):
        return recognizer
    # CoreML EP freezes SCRFD's dynamic H/W at 640, so other det sizes crash mid-inference.
    print(
        "warning: CoreML execution failed at this det-size, falling back to CPU",
        file=sys.stderr,
    )
    return _build_recognizer(det_size, ["CPUExecutionProvider"])


def analyze_faces(recognizer: Recognizer, frame_bgr: MatLike) -> list[ObservedFace]:
    height, width = frame_bgr.shape[0], frame_bgr.shape[1]
    observations: list[ObservedFace] = []
    for raw in recognizer.analysis.get(frame_bgr):
        raw_kps = raw.kps
        face = face_from_detection(
            np.asarray(raw.bbox, dtype=np.float64),
            float(raw.det_score),
            None if raw_kps is None else np.asarray(raw_kps, dtype=np.float64),
            frame_width=width,
            frame_height=height,
        )
        embedding_array = np.asarray(raw.normed_embedding, dtype=np.float64)
        embedding = tuple(float(value) for value in embedding_array)
        observations.append(ObservedFace(face=face, embedding=embedding))
    return observations


def print_provider_report(recognizer: Recognizer) -> None:
    print(f"ort session providers: {', '.join(recognizer.active_providers)}")


def draw_decisions(
    frame_bgr: MatLike, observations: Sequence[ObservedFace], decisions: Sequence[MatchDecision]
) -> None:
    for observation, decision in zip(observations, decisions, strict=True):
        text, color = decision_label(decision)
        x1, y1, x2, y2 = observation.face.box
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame_bgr,
            text,
            label_origin(observation.face.box),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _exit_on_corrupt_store(corrupt: StoreCorrupt) -> typer.Exit:
    print(f"error: enrollment store {corrupt.path} is corrupt:", file=sys.stderr)
    print(corrupt.detail, file=sys.stderr)
    return typer.Exit(code=1)


def load_store_for_enroll(path: Path) -> PeopleStore:
    """A missing store is normal before the first enrollment."""
    match load_store(path):
        case StoreLoaded(store=store):
            return store
        case StoreMissing():
            return PeopleStore(people=[])
        case StoreCorrupt() as corrupt:
            raise _exit_on_corrupt_store(corrupt)
        case _ as unreachable:
            assert_never(unreachable)


def load_store_for_match(path: Path) -> PeopleStore:
    """Matching without any enrollment is a user error, not an empty result."""
    match load_store(path):
        case StoreLoaded(store=store):
            return store
        case StoreMissing(path=missing_path):
            print(
                f"error: no enrollment store at {missing_path}; run enroll first",
                file=sys.stderr,
            )
            raise typer.Exit(code=1)
        case StoreCorrupt() as corrupt:
            raise _exit_on_corrupt_store(corrupt)
        case _ as unreachable:
            assert_never(unreachable)


def _capture_samples_from_camera(
    recognizer: Recognizer,
    camera: int,
    samples_target: int,
    timeout_s: float,
) -> list[tuple[float, ...]]:
    capture = open_camera(camera)
    if capture is None:
        print(f"error: could not open camera {camera} via AVFoundation", file=sys.stderr)
        raise typer.Exit(code=1)

    samples: list[tuple[float, ...]] = []
    last_sample_at = 0.0
    deadline = time.monotonic() + timeout_s
    consecutive_failures = 0
    try:
        while len(samples) < samples_target and time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    print("error: camera reads keep failing, giving up", file=sys.stderr)
                    break
                continue
            consecutive_failures = 0
            now = time.monotonic()
            if now - last_sample_at < ENROLL_SAMPLE_INTERVAL_S:
                continue
            observations = analyze_faces(recognizer, frame)
            if len(observations) != 1:
                continue
            last_sample_at = now
            samples.append(observations[0].embedding)
            print(f"sample {len(samples)}/{samples_target} captured")
    finally:
        capture.release()
    return samples


def _capture_samples_from_images(
    recognizer: Recognizer, image_paths: Sequence[Path]
) -> list[tuple[float, ...]]:
    samples: list[tuple[float, ...]] = []
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"warning: could not decode {image_path}, skipping", file=sys.stderr)
            continue
        observations = analyze_faces(recognizer, frame)
        if len(observations) == 0:
            print(f"warning: no face found in {image_path}, skipping", file=sys.stderr)
            continue
        if len(observations) > 1:
            print(
                f"warning: {len(observations)} faces in {image_path}, using highest-score face",
                file=sys.stderr,
            )
        best = max(observations, key=lambda observation: observation.face.score)
        samples.append(best.embedding)
        print(f"sample from {image_path.name} (det score {best.face.score:.2f})")
    return samples


@app.command()
def enroll(
    name: Annotated[str, typer.Argument(help="Person name to enroll samples under.")],
    camera: Annotated[int, typer.Option(help="Camera device index (AVFoundation).")] = 0,
    image: Annotated[
        list[Path] | None,
        typer.Option("--image", exists=True, dir_okay=False, help="Enroll from image file(s)."),
    ] = None,
    samples: Annotated[int, typer.Option(help="Camera samples to capture.")] = 5,
    timeout: Annotated[float, typer.Option(help="Camera capture timeout in seconds.")] = 60.0,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    store_path: Annotated[Path, typer.Option(help="Enrollment JSON path.")] = DEFAULT_STORE_PATH,
) -> None:
    """Capture face samples (camera or images) and store their embeddings under NAME."""
    store = load_store_for_enroll(store_path)
    recognizer = create_recognizer(det_size)
    print_provider_report(recognizer)

    if image is None:
        print(f"capturing {samples} sample(s) from camera {camera}; face the camera alone")
        new_samples = _capture_samples_from_camera(recognizer, camera, samples, timeout)
    else:
        new_samples = _capture_samples_from_images(recognizer, image)

    if len(new_samples) == 0:
        print("error: no samples captured, store unchanged", file=sys.stderr)
        raise typer.Exit(code=1)

    updated = upsert_person(store, name, new_samples)
    save_store(store_path, updated)
    total = next(len(p.embeddings) for p in updated.people if p.name == name)
    print(f"enrolled {len(new_samples)} sample(s) for '{name}' (total {total}) -> {store_path}")


@app.command(name="list")
def list_people(
    store_path: Annotated[Path, typer.Option(help="Enrollment JSON path.")] = DEFAULT_STORE_PATH,
) -> None:
    """Show enrolled people and their sample counts."""
    store = load_store_for_match(store_path)
    if len(store.people) == 0:
        print("no people enrolled")
        return
    for person in store.people:
        print(f"{person.name}: {len(person.embeddings)} sample(s)")


@app.command(name="match-image")
def match_image(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Image to match.")],
    threshold: Annotated[
        float, typer.Option(help="Cosine decision threshold.")
    ] = DEFAULT_THRESHOLD,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    store_path: Annotated[Path, typer.Option(help="Enrollment JSON path.")] = DEFAULT_STORE_PATH,
) -> None:
    """Detect every face in an image and print its best-matching enrolled person."""
    store = load_store_for_match(store_path)
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"error: could not decode image {path}", file=sys.stderr)
        raise typer.Exit(code=1)

    recognizer = create_recognizer(det_size)
    print_provider_report(recognizer)
    observations = analyze_faces(recognizer, frame)
    print(f"faces: {len(observations)}")
    for index, observation in enumerate(observations):
        decision = decide_match(observation.embedding, store, threshold)
        match decision:
            case Matched(name=name, similarity=similarity):
                verdict = f"matched '{name}' similarity={similarity:.4f}"
            case BelowThreshold(nearest_name=nearest_name, nearest_similarity=nearest_similarity):
                verdict = f"unknown (nearest '{nearest_name}' similarity={nearest_similarity:.4f})"
            case NoCandidates():
                verdict = "unknown (no enrolled samples)"
            case _ as unreachable:
                assert_never(unreachable)
        print(f"  [{index}] box={observation.face.box} {verdict}")


@dataclass(frozen=True)
class LiveMatchReport:
    published_frames: int
    end_to_end_fps: float
    face_observations: int
    matched_observations: int
    matched_similarities_by_name: dict[str, list[float]]


def _frame_match_line(decisions: Sequence[MatchDecision]) -> str:
    return " | ".join(decision_label(decision)[0] for decision in decisions)


def _live_loop(
    capture: cv2.VideoCapture,
    recognizer: Recognizer,
    store: PeopleStore,
    server: SyphonMetalServer,
    threshold: float,
    duration_s: float,
    flip: bool,
) -> LiveMatchReport:
    run_loop_pump = make_run_loop_pump()
    meter = FpsMeter(FPS_REPORT_INTERVAL_S)
    texture: MetalTexture | None = None
    consecutive_failures = 0
    face_observations = 0
    matched_observations = 0
    matched_similarities_by_name: dict[str, list[float]] = {}
    frame_index = 0
    deadline = time.monotonic() + duration_s

    while time.monotonic() < deadline:
        ok, frame = capture.read()
        if not ok:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                print("error: camera reads keep failing, giving up", file=sys.stderr)
                break
            continue
        consecutive_failures = 0

        observations = analyze_faces(recognizer, frame)
        decisions = [
            decide_match(observation.embedding, store, threshold) for observation in observations
        ]
        for decision in decisions:
            face_observations += 1
            match decision:
                case Matched(name=name, similarity=similarity):
                    matched_observations += 1
                    matched_similarities_by_name.setdefault(name, []).append(similarity)
                case BelowThreshold() | NoCandidates():
                    pass
                case _ as unreachable:
                    assert_never(unreachable)
        if len(decisions) > 0:
            print(f"frame {frame_index}: {_frame_match_line(decisions)}")

        draw_decisions(frame, observations, decisions)
        rgba = bgr_to_rgba(frame)
        height, width = rgba.shape[0], rgba.shape[1]
        texture = ensure_texture(texture, server.device, width, height)
        copy_image_to_mtl_texture(rgba, texture)
        server.publish_frame_texture(texture, is_flipped=flip)
        run_loop_pump.update_run_loop()
        frame_index += 1

        interval_fps = meter.tick(time.monotonic())
        if interval_fps is not None:
            print(f"fps: {interval_fps:.1f}")

    summary = meter.summary()
    return LiveMatchReport(
        published_frames=summary.total_frames,
        end_to_end_fps=summary.mean_fps,
        face_observations=face_observations,
        matched_observations=matched_observations,
        matched_similarities_by_name=matched_similarities_by_name,
    )


def _print_live_report(report: LiveMatchReport) -> None:
    print(f"published {report.published_frames} frames, end-to-end fps {report.end_to_end_fps:.1f}")
    if report.face_observations == 0:
        print("no faces observed")
        return
    match_rate = report.matched_observations / report.face_observations
    print(
        f"match rate: {report.matched_observations}/{report.face_observations} ({match_rate:.0%})"
    )
    for name, similarities in report.matched_similarities_by_name.items():
        p50 = statistics.median(similarities)
        print(f"  {name}: similarity p50 {p50:.4f} over {len(similarities)} match(es)")


@app.command()
def live(
    camera: Annotated[int, typer.Option(help="Camera device index (AVFoundation).")] = 0,
    duration: Annotated[float, typer.Option(help="Seconds to run.")] = 10.0,
    threshold: Annotated[
        float, typer.Option(help="Cosine decision threshold.")
    ] = DEFAULT_THRESHOLD,
    det_size: Annotated[int, typer.Option(help="Square detector input size.")] = 640,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = "web-cam-mask-poc3",
    store_path: Annotated[Path, typer.Option(help="Enrollment JSON path.")] = DEFAULT_STORE_PATH,
    flip: Annotated[
        bool, typer.Option("--flip/--no-flip", help="Publish frames as vertically flipped.")
    ] = True,
) -> None:
    """Match live camera faces against enrolled people and publish annotations to Syphon."""
    store = load_store_for_match(store_path)
    recognizer = create_recognizer(det_size)
    print_provider_report(recognizer)

    capture = open_camera(camera)
    if capture is None:
        print(f"error: could not open camera {camera} via AVFoundation", file=sys.stderr)
        raise typer.Exit(code=1)

    server = SyphonMetalServer(server_name)
    try:
        print(f"publishing to Syphon server '{server_name}' for {duration:.0f}s")
        report = _live_loop(capture, recognizer, store, server, threshold, duration, flip)
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    finally:
        server.stop()
        capture.release()

    if report.published_frames == 0:
        print("error: no frames were published", file=sys.stderr)
        raise typer.Exit(code=1)
    _print_live_report(report)


if __name__ == "__main__":
    app()
