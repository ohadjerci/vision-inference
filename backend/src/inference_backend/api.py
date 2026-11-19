"""HTTP interface to the reusable inference pipeline."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal

import torch
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from inference_backend.model_loader import LoadedModel, load_model
from inference_backend.predictor import class_labels, predict, validate_model
from inference_backend.settings import Settings, UploadLimits

logger = logging.getLogger(__name__)
Mode = Literal["mnist", "defect"]


@dataclass
class ModelState:
    model: LoadedModel | None = None
    error: str = ""
    lock: Lock = field(default_factory=Lock)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.limits = UploadLimits.from_env()
    app.state.models = {}
    for mode in ("mnist", "defect"):
        state = ModelState()
        app.state.models[mode] = state
        try:
            model = load_model(Settings.from_env(mode=mode))
            validate_model(model)
            state.model = model
        except Exception:
            logger.exception("Could not initialize %s model", mode)
            state.error = (
                f"{mode.upper()} model unavailable; check model configuration and API logs"
            )
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    states: dict[str, ModelState] = request.app.state.models
    ready = sum(state.model is not None for state in states.values())
    return {
        "status": "ok" if ready == len(states) else "degraded" if ready else "unavailable",
        "cuda_available": torch.cuda.is_available(),
        "modes": {
            mode: {
                "ready": state.model is not None,
                "error": state.error,
                "model_name": state.model.name if state.model else None,
                "model_version": state.model.version if state.model else None,
            }
            for mode, state in states.items()
        },
        "limits": asdict(request.app.state.limits),
    }


def save_upload(file: UploadFile, path: Path, limits: UploadLimits) -> None:
    """Bound the copy and decode the image before invoking the model."""
    total = 0
    with path.open("wb") as destination:
        while chunk := file.file.read(min(64 * 1024, limits.max_bytes + 1 - total)):
            total += len(chunk)
            if total > limits.max_bytes:
                raise HTTPException(status_code=413, detail="Image exceeds the upload byte limit")
            destination.write(chunk)
    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise HTTPException(status_code=400, detail="Upload a PNG or JPEG image")
            if image.width * image.height > limits.max_pixels:
                raise HTTPException(status_code=413, detail="Image exceeds the pixel limit")
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(
                    status_code=400, detail="Upload a single-frame PNG or JPEG image"
                )
            image.verify()
        with Image.open(path) as image:
            image.load()
    except Image.DecompressionBombError as error:
        raise HTTPException(
            status_code=413, detail="Image exceeds the safe pixel limit"
        ) from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise HTTPException(status_code=400, detail="Invalid or damaged PNG/JPEG image") from error


@app.post("/predict")
def predict_image(
    request: Request,
    file: UploadFile,
    device: Annotated[Literal["cpu", "cuda"], Form()] = "cpu",
    mode: Annotated[Mode, Form()] = "mnist",
) -> dict[str, object]:
    try:
        state: ModelState = request.app.state.models[mode]
        if state.model is None:
            raise HTTPException(status_code=503, detail=state.error)
        if device == "cuda" and not torch.cuda.is_available():
            raise HTTPException(status_code=503, detail="CUDA is unavailable on the backend")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "upload.png"
            save_upload(file, path, request.app.state.limits)
            with state.lock:
                model = state.model
                target = torch.device(device)
                if model.device != target:
                    model.network.to(target)
                    model = replace(model, device=target)
                    state.model = model
                if device == "cuda":
                    torch.cuda.synchronize()
                started = perf_counter()
                prediction = predict(model, path, model.metadata)
                if device == "cuda":
                    torch.cuda.synchronize()
                latency_ms = (perf_counter() - started) * 1000
                return {
                    **asdict(prediction),
                    "mode": mode,
                    "label": class_labels(model.metadata)[prediction.prediction],
                    "device": device,
                    "latency_ms": latency_ms,
                }
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Prediction failed for %s", mode)
        raise HTTPException(status_code=500, detail="Prediction failed") from error
    finally:
        file.file.close()


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=8000)
