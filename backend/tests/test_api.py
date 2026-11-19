"""Exercise both HTTP modes without a live registry."""

from collections.abc import Iterator
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from inference_backend import api
from inference_backend.predictor import Prediction
from inference_backend.settings import Settings, UploadLimits


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (28, 28)) -> bytes:
    image = BytesIO()
    Image.new("RGB", size, color="white").save(image, format=fmt)
    return image.getvalue()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, loaded_model, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setattr(
        api.Settings, "from_env", lambda **kw: Settings("http://mlflow:5000", cache_dir=tmp_path)
    )
    defect = replace(
        loaded_model,
        name="PCB",
        version="2",
        metadata={
            "image_size": [4, 7],
            "input_shape": [3, 4, 7],
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
            "labels": ["OK", "defective"],
        },
        network=torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)
        ),
    )
    monkeypatch.setattr(api, "load_model", Mock(side_effect=[loaded_model, defect]))
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_and_reuse_model(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []

    def fake_predict(model: object, path: Path, metadata: object) -> Prediction:
        assert model is api.app.state.models["mnist"].model
        assert path.exists()
        with Image.open(path) as image:
            assert image.format == "PNG"
        seen.append(path)
        return Prediction(7, 0.95, "7")

    monkeypatch.setattr(api, "predict", fake_predict)
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["modes"]["defect"]["model_name"] == "PCB"
    assert health["limits"] == {"max_bytes": 10485760, "max_pixels": 25000000}
    for _ in range(2):
        response = client.post(
            "/predict", files={"file": ("digit.png", image_bytes(), "image/png")}
        )
        body = response.json()
        assert body.pop("latency_ms") >= 0
        assert body == {
            "prediction": 7,
            "label": 7,
            "mode": "mnist",
            "confidence": 0.95,
            "model_version": "7",
            "device": "cpu",
        }
    assert api.load_model.call_count == 2
    assert all(not path.exists() for path in seen)


@pytest.mark.parametrize("mode,label_type", [("mnist", int), ("defect", str)])
def test_real_prediction_for_each_mode(client, mode, label_type):
    response = client.post(
        "/predict", data={"mode": mode}, files={"file": ("image.jpg", image_bytes("JPEG"))}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert isinstance(body["label"], label_type)
    assert body["label"] == api.app.state.models[mode].model.metadata["labels"][body["prediction"]]
    assert 0 <= body["confidence"] <= 1


@pytest.mark.parametrize("data", [b"invalid", b"", image_bytes("GIF")])
def test_invalid_image(client, data):
    response = client.post("/predict", files={"file": ("fake.png", data, "image/png")})
    assert response.status_code == 400


def test_truncated_image(client):
    data = image_bytes()[:-15]
    assert client.post("/predict", files={"file": ("broken.png", data)}).status_code == 400


def test_missing_file_and_invalid_selection(client):
    assert client.post("/predict").status_code == 422
    for data in ({"device": "invalid"}, {"mode": "unknown"}):
        assert (
            client.post(
                "/predict", data=data, files={"file": ("digit.png", image_bytes())}
            ).status_code
            == 422
        )


@pytest.mark.parametrize("limits", [UploadLimits(max_bytes=10), UploadLimits(max_pixels=10)])
def test_upload_limits(client, limits):
    api.app.state.limits = limits
    response = client.post("/predict", files={"file": ("image.png", image_bytes())})
    assert response.status_code == 413


def test_byte_limit_inclusive(client):
    data = image_bytes()
    api.app.state.limits = UploadLimits(max_bytes=len(data), max_pixels=784)
    assert client.post("/predict", files={"file": ("image.png", data)}).status_code == 200


def test_pillow_bomb(client, monkeypatch):
    monkeypatch.setattr(api.Image, "MAX_IMAGE_PIXELS", 1)
    assert client.post("/predict", files={"file": ("image.png", image_bytes())}).status_code == 413


def test_animation_rejected(client):
    data = BytesIO()
    Image.new("RGB", (2, 2)).save(
        data, "PNG", save_all=True, append_images=[Image.new("RGB", (2, 2), "white")]
    )
    assert (
        client.post("/predict", files={"file": ("animated.png", data.getvalue())}).status_code
        == 400
    )


@pytest.mark.parametrize("error", [RuntimeError("model failed"), ValueError("bad logits")])
def test_prediction_failure_cleans_up(client, monkeypatch, error):
    paths: list[Path] = []

    def fail(model, path, metadata):
        paths.append(path)
        raise error

    monkeypatch.setattr(api, "predict", fail)
    response = client.post("/predict", files={"file": ("digit.png", image_bytes())})
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}
    assert paths and not paths[0].exists()


def test_main_starts_server(monkeypatch):
    run = Mock()
    monkeypatch.setattr(api.uvicorn, "run", run)
    api.main()
    run.assert_called_once_with(api.app, host="0.0.0.0", port=8000)


def test_device_selection(client, monkeypatch):
    monkeypatch.setattr(api.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(api.torch.cuda, "synchronize", Mock())
    seen: list[str] = []

    def fake_predict(model, path, metadata):
        seen.append(str(model.device))
        return Prediction(7, 0.95, "7")

    monkeypatch.setattr(api, "predict", fake_predict)
    network = Mock()
    state = api.app.state.models["mnist"]
    state.model = replace(state.model, network=network)
    for device in ("cuda", "cuda", "cpu"):
        response = client.post(
            "/predict", data={"device": device}, files={"file": ("digit.png", image_bytes())}
        )
        assert response.status_code == 200
        assert response.json()["device"] == device
    assert seen == ["cuda", "cuda", "cpu"]
    assert network.to.call_count == 2
    assert api.app.state.models["defect"].model.device == torch.device("cpu")
    assert api.load_model.call_count == 2


def test_unavailable_device(client, monkeypatch):
    monkeypatch.setattr(api.torch.cuda, "is_available", lambda: False)
    response = client.post(
        "/predict", data={"device": "cuda"}, files={"file": ("digit.png", image_bytes())}
    )
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


@pytest.mark.parametrize("failed", ["mnist", "defect", "both", "metadata"])
def test_independent_model_failures(monkeypatch, loaded_model, tmp_path, failed):
    monkeypatch.setattr(
        api.Settings, "from_env", lambda **kw: Settings("http://mlflow:5000", cache_dir=tmp_path)
    )
    bad = replace(loaded_model, metadata={})
    models = [
        RuntimeError("registry unreachable") if failed in ("mnist", "both") else loaded_model,
        RuntimeError("missing PCB")
        if failed in ("defect", "both")
        else bad
        if failed == "metadata"
        else loaded_model,
    ]
    monkeypatch.setattr(api, "load_model", Mock(side_effect=models))
    with TestClient(api.app) as client:
        health = client.get("/health").json()
        assert health["status"] == ("unavailable" if failed == "both" else "degraded")
        for mode in ("mnist", "defect"):
            response = client.post(
                "/predict", data={"mode": mode}, files={"file": ("image.png", image_bytes())}
            )
            assert response.status_code == (200 if health["modes"][mode]["ready"] else 503)
            if response.status_code == 503:
                assert "check model configuration" in response.json()["detail"]


def test_upload_closed_and_temp_cleaned_on_invalid_data(tmp_path):
    file = api.UploadFile(BytesIO(b"bad"))
    request = Mock()
    request.app.state.models = {"mnist": api.ModelState(model=Mock())}
    request.app.state.limits = UploadLimits()
    with pytest.raises(api.HTTPException):
        api.predict_image(request, file)
    assert file.file.closed
