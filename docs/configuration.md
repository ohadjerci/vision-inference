# Configuration

Run commands from the **inference repository root**. Compose reads the root `.env`
and maps supported values into the container. The Python package itself reads
process environment variables; it does not load a `.env` file automatically.

## Environment variables

| Variable | Compose default | Meaning |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | HTTP(S) server for registry lookup and downloads. |
| `MODEL_NAME` | `MNIST` | Nonempty registered model name; `/` and `@` are rejected. |
| `MODEL_VERSION` | empty | Positive integer version; empty selects the `best_model` alias. |
| `MODEL_CACHE_DIR` | `/home/inference/.cache/models` | Writable download directory. |
| `LOCAL_UID`, `LOCAL_GID` | `1000:1000` | User for the lockfile maintenance service only. |

See [`.env.example`](../.env.example). Per-run Compose `-e` values override the
container environment. `settings.py` validates the server URL and version and
checks cache write access before loading a model.

For callers using the Python package outside Compose, the URI fallback is
`http://localhost:50001` and the cache fallback is
`~/.cache/vision-inference`. Containers use the different defaults above.

## Model selection

By default, each invocation resolves `MNIST@best_model` once, then downloads its
exact numeric version. The selected alias is fixed by the loader; it is not a
configurable environment value.

Select a specific version instead, replacing `1` with an existing version:

```bash
docker compose run --rm -e MODEL_VERSION=1 backend /inputs/digit.png
```

Missing aliases, unavailable versions, incompatible metadata, and network failures
are errors. The loader does not choose another version or fall back to a cached
model silently. The [architecture guide](architecture.md#selection-requirement-mismatch)
explains the training-side validation/test-loss mismatch.

## Device selection

The CLI defaults to CPU; use `--device cpu` to select it explicitly. For CUDA,
install the NVIDIA driver and NVIDIA Container Toolkit and expose the GPU:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml run --build --rm backend --device cuda /inputs/digit.png
```

The GPU image uses PyTorch with CUDA 12.4. A compatible driver is required.
CUDA selection reports an error when unavailable, without falling back to CPU.

## Input and cache paths

The host path `inputs/example.jpg` maps to `/inputs/example.jpg` in the container.
Pass the container path to the CLI. Images must be readable by the runtime's
non-root user (`inference`, UID 1000); the input mount is read-only.

The named cache volume is mounted at `/home/inference/.cache/models`. Changing
`MODEL_CACHE_DIR` does not move that mount: another path must be writable, and
its downloads are ephemeral unless you also provide a persistent mount.
For a fresh temporary download during troubleshooting:

```bash
docker compose run --rm -e MODEL_CACHE_DIR=/tmp/model-check \
  backend /inputs/digit.png
```

Keep `.env`, input images, caches, and generated outputs out of Git. Commit the
shareable example and dependency lockfile instead.

## Prediction modes and model metadata

The web API uses `MODEL_NAME`/`MODEL_VERSION` for MNIST and
`DEFECT_MODEL_NAME`/`DEFECT_MODEL_VERSION` for defects (default `PCB`, empty version).
Both resolve `best_model` when no numeric version is set and share the tracking URI
and cache. Restart the API to change a selected model/version. Models initialize
independently; `/health` reports readiness, selected name/version, and a diagnostic
for each mode. Detailed failures are logged by the API. CLI model selection and
output remain unchanged.

`MAX_UPLOAD_BYTES` (default `10485760`) and `MAX_IMAGE_PIXELS` (default `25000000`)
are positive integers for HTTP image validation. The frontend obtains these limits
from `/health`; enforcement uses decoded image content on the backend. Pillow's
built-in decompression-bomb ceiling remains an additional upper bound. Configure a
reverse proxy request-body limit too when deploying publicly: multipart parsing
happens before endpoint validation and may spool the request to disk.

Models must be trusted MLflow PyTorch packages returning one finite logits vector
with one entry per ordered `labels` value. Labels must be unique nonempty strings
or integers; optional `num_classes` must agree. The API validates the contract with
a single zero-input forward pass before marking a model ready. Confidence uses
softmax over these logits; probability-output or single-logit binary models need
a compatible export rather than silently reinterpreting their output.

Preprocessing converts PNG/JPEG to grayscale or RGB, resizes, scales pixels to
`[0, 1]`, and applies `(pixels - mean) / std`. Required `image_size` is `[H, W]`;
optional `input_shape` is `[C, H, W]` and must agree. Only 1 or 3 channels are
supported. Without an explicit shape/channels setting, the legacy normalization
vector length determines channels (one by default). Mean/std may be scalar or
channel-matched; values must be finite and std positive. Optional `interpolation`
accepts `nearest`, `bilinear`, `bicubic`, or `lanczos`, defaulting to bilinear.

A `preprocessing` dictionary may provide `channels`, `image_size`, `mean`, `std`,
and `interpolation` when top-level entries are absent. Duplicate entries must
agree, including channels versus input shape. `train_transforms` is descriptive
training-only metadata and is never executed. Unsupported dictionary settings are
rejected. Legacy `mnist-v1` and transform-name lists containing `Resize`, `ToTensor`,
and `Normalize` remain supported descriptions; dimensions and normalization still
come from explicit metadata. There is no implicit cropping, inversion, centering,
or execution of arbitrary transforms. Models requiring other preprocessing need
an explicit supported implementation before use.

The current PCB metadata defines ordered labels `OK`, `defective`, input shape
`[3, 256, 256]`, bilinear resizing, and RGB mean/std `[0.5, 0.5, 0.5]`. Its
`class_mapping` groups HS/QS/YW/ZW into `defective`; it does not expose subtype
predictions. These labels and parameters belong to the artifact and need no
frontend configuration.
