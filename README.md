# Vision Inference

## Project overview

Run standalone image predictions on CPU or NVIDIA GPU using a model from the shared MLflow
registry. **The web page supports MNIST digit recognition and PCB defect classification.** The installed
Python backend downloads a packaged model without importing the training checkout.

[ML Engineering Lab](https://github.com/ohadjerci/ml-engineering-lab) trains,
evaluates, and registers models. This project provides the `vision-infer` CLI and a browser page for MNIST drawing and defect-image classification.

## Pipeline overview

![Vision inference pipeline: CI checks, the shared MLflow registry, the Python backend for model loading and CPU/CUDA prediction, and the React frontend exchanging image requests and JSON results with FastAPI.](docs/images/vision-inference-pipeline.png)

The separate training project publishes models to MLflow. Inference resolves the selected
version, downloads its model and metadata, and preprocesses images for prediction.
The web app supports MNIST digits and PCB classification; the CLI provides digit predictions.
The React frontend sends the image, prediction mode, and selected device to the FastAPI
backend, then displays the returned prediction. The CLI uses the backend directly.

## Prerequisites

- Linux x86-64, Git access to this repository, Docker Engine, and Docker Compose.
- The training project's MLflow server running on the same Docker host, with the
  shared `vision-mlflow` network already created.
- A compatible registered `MNIST` version, with a `best_model` alias for the
  default command. Follow the training project's quick start first.
- For defect classification: a compatible `PCB` registry model and a PNG/JPEG image.
- For CLI predictions: a PNG or JPEG digit image. The drawing app needs no input file.
- For the drawing app: Node.js 20.19+ or 22.12+ and npm on the host.
  CPU inference needs no GPU, host Python, or host uv.
- For CUDA: a compatible NVIDIA GPU and driver, plus the NVIDIA Container Toolkit.
- [just](https://github.com/casey/just) is optional and provides shortcuts for Docker commands.

See [shared-server setup](docs/mlflow.md) if the server, network, or model is missing.

## Web app quick start

`just api-up` starts only the backend. **The drawing app is at
[http://localhost:5173](http://localhost:5173)** after you start the frontend too.
Port 8000 serves the API and its [interactive docs](http://127.0.0.1:8000/docs).

Clone the repository and enter it before running commands:

```bash
git clone https://github.com/ohadjerci/vision-inference.git
cd vision-inference
```

With the shared MLflow server running, create local configuration and start both
parts from the repository root:

```bash
just setup           # Create .env without overwriting existing configuration
just app             # Start the CPU API, install frontend dependencies, and run Vite
```

For GPU access, use `just app gpu`. You can also start each part separately:

```bash
just api-up          # Start the CPU API in Docker in the background
just web             # Install frontend dependencies and start the web app
```

`just web` requires Node.js 20.19+ or 22.12+ and npm. Keep its terminal running.
Open the URL printed by Vite (normally **http://localhost:5173**; another port is
used if 5173 is busy). No input image or frontend `.env` is needed for drawing.

1. Wait for **Backend connected** in the app.
2. Draw one digit from **0 to 9** using your mouse or touch.
3. Leave **Compute device** on **CPU**, then click **Predict digit**.
4. Read the prediction, confidence, model version, and inference time. Use **Clear**
   to try another digit.

For GPU inference, start with `just api-up gpu`, then select **GPU (CUDA)** in
the app. The option is disabled when the backend has no CUDA device.

Stop the frontend with **Ctrl+C**, and stop the API with `just api-down`.
If the app says **Backend unavailable**, check `docker compose logs --tail 50 api`
and [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health), then reload the
page after the API finishes loading the model. See [troubleshooting](docs/troubleshooting.md)
for registry or network errors. For commands without `just`, see [Drawing interface](#drawing-interface).

### URLs and connection problems

| Page | Local address | What it does |
| --- | --- | --- |
| Drawing app | [http://localhost:5173](http://localhost:5173) | Draw digits and view predictions; requires `just web` or `just app` |
| API documentation | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | Try the HTTP endpoints interactively |
| API health | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) | Reports readiness and whether CUDA is available |

`just urls` prints these addresses. It does not start services.

- **Site cannot be reached on port 5173:** run `just web` and leave the terminal
  open. If Vite chooses another port, open its printed URL. Starting only
  `just api-up` does not start this page.
- **Backend unavailable:** run `just status`, `just api-health`, and `just api-logs`.
  The container can be running while the model is still loading. Once health
  returns `status: ok`, reload the app to repeat its connection check.
- **API startup fails:** check the logs for a missing `vision-mlflow` network,
  unreachable MLflow server, or missing registered model/alias. See
  [shared-server setup](docs/mlflow.md) and [troubleshooting](docs/troubleshooting.md).
- **Browser on another computer or using an SSH workspace:** `localhost` refers
  to the browser's computer. Forward port 5173 from the machine running Vite;
  forward 8000 too if you want to open API docs or health directly. The frontend's
  `/api` proxy talks to the backend on the server.

### Which model is used?

The root `.env` controls model selection:

```dotenv
MLFLOW_TRACKING_URI=http://mlflow:5000
MODEL_NAME=MNIST
MODEL_VERSION=
```

An empty `MODEL_VERSION` resolves the **`best_model` alias** for `MNIST` in the
shared MLflow registry. This uses the alias assigned by the training project;
the inference app does not compare model scores or pick the newest version.
To pin a model, set `MODEL_VERSION` to an existing positive numeric version,
for example `MODEL_VERSION=3` if version 3 exists in your registry.

The API loads the selected version once at startup. After editing `.env` or
changing the registry alias, run `just api-down` followed by `just api-up` (or
`just api-up gpu`) to reload it. CLI commands resolve selection on each run.
Each prediction returns `model_version`, also shown in the drawing app.
Choosing CPU or GPU changes the compute device, not the selected model.

## CLI quick start

Run commands in the **inference repository root** after cloning.

1. **Get the project.**

   ```bash
   git clone https://github.com/ohadjerci/vision-inference.git
   cd vision-inference
   ```

2. **Create local configuration.** Keep an existing `.env` if already configured.

   ```bash
   cp .env.example .env
   ```

   The example uses `http://mlflow:5000`, model `MNIST`, and the `best_model` alias.
   A numeric version can be selected [explicitly](docs/configuration.md#model-selection).

3. **Place an image in the input directory.** Replace the source path below with
   your image's real path. The filename inside the container will be `/inputs/digit.png`.

   ```bash
   mkdir -p inputs
   cp /absolute/path/to/your/digit.png inputs/digit.png
   ```

4. **Build and run.**

   ```bash
   docker compose build backend
   docker compose run --rm backend /inputs/digit.png
   ```

   CPU is the default. To use CUDA, expose the GPU with the optional Compose file:

   ```bash
   docker compose -f compose.yaml -f compose.gpu.yaml run --build --rm backend --device cuda /inputs/digit.png
   ```

   CUDA selection fails if no compatible GPU is available; it does not fall back to CPU.

   With `just` installed, use `just run /inputs/digit.png cpu` or
   `just run /inputs/digit.png gpu`. The device defaults to CPU when omitted.
   Run `just` to list the available recipes.

## Two prediction modes

One page provides **MNIST digits** and **Defect classification** tabs. Open
`http://localhost:5173` using the startup commands below. MNIST is selected first:
draw a light digit on the dark canvas and click **Predict digit**. Switch to
**Defect classification**, choose a PNG/JPEG, inspect the preview, and click
**Classify image**. The result shows the class label, percentage confidence,
model version, device, and inference time. Each tab preserves its input and result.
Replace or remove an uploaded image to clear its previous prediction.

The API uses independently configured registry models from the shared trusted
MLflow server:

```dotenv
MODEL_NAME=MNIST
MODEL_VERSION=
DEFECT_MODEL_NAME=PCB
DEFECT_MODEL_VERSION=
MAX_UPLOAD_BYTES=10485760
MAX_IMAGE_PIXELS=25000000
```

An empty version resolves that model's `best_model` alias once at startup. Set a
numeric version to pin either mode, then rebuild/restart the API (`just api-up`).
Both models use `MLFLOW_TRACKING_URI` and `MODEL_CACHE_DIR`. No additional model
configuration is needed for the current registry's MNIST and PCB models. A missing
or incompatible model disables prediction only in its tab; check API logs, correct the settings
or model metadata, restart the API, and reload the page.

The published PCB model predicts **OK** or **defective**; it does not identify
individual defect subtypes. Labels are read in output-index order from each
model's `labels` metadata. Preprocessing reads `image_size` (height, width),
`input_shape` (channels, height, width), `mean`, `std`, and optional `interpolation`.
The current PCB artifact specifies RGB, 256 × 256, bilinear resizing, and mean/std
`[0.5, 0.5, 0.5]`; these values are metadata, not frontend constants. See
[the metadata contract](docs/configuration.md#prediction-modes-and-model-metadata).
Confidence is the winning softmax probability, not a calibrated accuracy estimate.

Uploads must be nonempty, single-frame PNG/JPEG images. Defaults allow 10 MiB and
25 million decoded pixels; the backend enforces both limits, validates image
contents, and rejects damaged files. The page reads limits and per-mode readiness
from `/health`. File selection, preview validation, prediction loading, and errors
are displayed in the selected tab. CPU is the default; CUDA selection uses the
existing GPU setup for either mode.

The prediction API accepts multipart fields `file`, `mode` (`mnist` or `defect`),
and `device` (`cpu` or `cuda`). Omitting `mode` preserves MNIST behavior. Responses
retain `prediction` (output index), `confidence`, `model_version`, `device`, and
`latency_ms`, and add `mode` and `label` (the metadata label). CLI JSON is unchanged.
For example, from the host:

```bash
curl --fail --show-error http://127.0.0.1:8000/predict \
  -F mode=defect -F device=cpu -F file=@/path/to/pcb.jpg
```

Invalid images return HTTP 400, oversized images 413, invalid mode/device or missing
file 422, unavailable model/device 503, and model execution failures 500. `/health`
remains HTTP 200 for a running API and reports `status` as `ok`, `degraded`, or
`unavailable`, plus `modes`, upload `limits`, and `cuda_available`. Check each mode's
`ready` field rather than treating HTTP 200 as proof that both models loaded.
Model initialization finishes before the API starts accepting requests.

## Drawing interface

Start the shared MLflow server and configure the root `.env` as described above. Then start
the API, which loads each selected model once and listens on `127.0.0.1:8000`:

```bash
docker compose up --build api
```

In another terminal, with Node.js 20.19+ or 22.12+ installed:

```bash
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) (or the Vite URL shown in the
terminal if that port is busy), draw a single digit, and select **Predict digit**.
The development server proxies `/api` to the local backend. Set `VITE_API_BASE_URL` for
another deployment; an API on another origin must allow that frontend origin via CORS.
The default needs no frontend `.env`. For a custom URL, copy
`frontend/.env.example` to `frontend/.env`, edit it, and restart Vite. The backend
does not currently configure CORS; cross-origin deployments need that configured
or a reverse proxy serving both under the same origin.
The API exposes `GET /health` and `POST /predict` with a PNG/JPEG in multipart field `file`
and optional `mode` (`mnist` or `defect`, default `mnist`) and `device`
(`cpu` or `cuda`, default `cpu`) fields.
The returned JSON includes the CLI prediction fields plus `label`, `mode`, `device`, and `latency_ms`. For a production frontend, run
`npm run build` and serve `frontend/dist` with a reverse proxy for `/api` or configure
an accessible API URL at build time.

To enable the GPU option, start the API with the CUDA image and GPU access:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build api
```

Alternatively, use `just api-up gpu` (or `just api-up cpu` for CPU). Stop the API
with `just api-down`.

Select **GPU (CUDA)** in the frontend. The API moves the loaded model to the chosen
device and serializes predictions while switching devices. Run each device on the same
drawing to compare the latest preprocessing and prediction time in milliseconds. This timing
excludes model transfer, queueing, and network time; initial runs can be slower. CUDA requires a compatible
NVIDIA GPU, driver, and NVIDIA Container Toolkit.

### Call the API from a terminal

With the API running and a local image at `inputs/digit.png`:

```bash
curl --fail --show-error http://127.0.0.1:8000/health
curl --fail --show-error http://127.0.0.1:8000/predict \
  -F 'file=@inputs/digit.png' -F 'device=cpu'
```

Use `device=cuda` for a GPU-enabled API. Unlike the container CLI, this `curl`
command reads the image from the host path. The response includes `prediction`,
`confidence`, `model_version`, `device`, and `latency_ms`.

## Command reference

Run `just` to list commands with descriptions. Devices default to `cpu`;
`gpu` and `cuda` both select CUDA.

| Command | Purpose |
| --- | --- |
| `just setup` | Create root `.env` if missing |
| `just app [device]` | Start the API and run the frontend in the foreground |
| `just api-up [device]` | Build/start only the API in the background |
| `just web` | Install locked frontend dependencies and run the drawing app |
| `just urls` | Print local addresses |
| `just status` | Show Docker service status; does not show the host frontend process |
| `just api-health` | Check API readiness and CUDA availability using host `curl` |
| `just api-logs` | Follow the last 50 API log lines; Ctrl+C stops following |
| `just api-down` | Stop the API; use Ctrl+C in the frontend terminal to stop Vite |
| `just build [device]` | Build a CLI runtime image |
| `just run /inputs/digit.png [device]` | Run one CLI prediction; run `just build` first for CPU |
| `just web-build` | Install dependencies and build static assets in `frontend/dist` |
| `just test` | Build the CPU test image and run backend tests |
| `just check` | Run backend Ruff lint/format checks and MyPy; run `just test` first |
| `just debug-up [device]` | Start a persistent debug container |
| `just bash` | Open a shell in the debug container |
| `just debug /inputs/digit.png [device]` | Wait for VS Code to attach, then predict |
| `just debug-down` | Stop the debug container |

`just app` and `just web` install dependencies with `npm ci` each time and need
npm registry access. After dependencies are installed, `cd frontend && npm run dev`
starts only Vite. Stopping the foreground frontend leaves the API running.
Frontend source edits reload automatically; rerun `just api-up` after backend
source changes to rebuild the image. These commands do not start or stop the
separate training project's MLflow server.

See [development checks](docs/development.md) for dependency validation, coverage,
and CI details. `just web-build` creates assets; it does not start a server or
configure the production `/api` reverse proxy.

## Debugging in VS Code

Install the VS Code Python and Python Debugger extensions, then open the repository
root in VS Code. The debug container uses the same MLflow network and model settings
as the runtime container.

1. Run `just debug-up cpu` or `just debug-up gpu` to build and start the persistent
   container. It remains running between debug sessions. Use `just bash` for a shell.
2. Set breakpoints in `backend/src`, then run `just debug /inputs/digit.png cpu` or
   `just debug /inputs/digit.png gpu` with the same device in a terminal. Both
   commands default to CPU. The command waits for a debugger to connect.
3. In VS Code, start **Attach to Docker inference** from Run and Debug. The CLI
   executes after attaching, and its output appears in the terminal running `just`.
4. Run `just debug-down` when finished. Run `just debug` again for another image;
   source edits are available in the container without rebuilding.

Use `just build cpu` or `just build gpu` to build a runtime image explicitly;
the default is CPU. `just bash` and `just debug-down` operate on the active
debug container regardless of its device.

The debugger listens on port 5678, published only on the host's loopback interface.

## Prediction example

From the **inference repository root**, for `inputs/digit.png`:

```bash
docker compose run --rm backend /inputs/digit.png
```

The successful output has this shape; values depend on the image and model:

```json
{"prediction": 7, "confidence": 0.98, "model_version": "1"}
```

- `prediction`: predicted digit, from 0 to 9.
- `confidence`: softmax probability for that digit, not a calibrated accuracy score.
- `model_version`: exact numeric registry version loaded for this invocation.

Use one light digit on a dark background. PNG/JPEG input is converted, resized,
and normalized according to the registered model's metadata. There is no automatic inversion, cropping, or
centering. A model trained only for a smoke test may produce poor predictions.

## Further documentation

- [MLflow and shared-server connectivity](docs/mlflow.md)
- [Environment variables and advanced configuration](docs/configuration.md)
- [Architecture, model loading, and selection mismatch](docs/architecture.md)
- [Development, tests, coverage, and CI](docs/development.md)
- [Troubleshooting and legacy model access](docs/troubleshooting.md)
- [Training repository](https://github.com/ohadjerci/ml-engineering-lab)
