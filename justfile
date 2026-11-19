set positional-arguments

# List commands and their descriptions.
default:
    @just --list

# Create the root .env only if it does not already exist.
setup:
    @if [ -f .env ]; then echo "Keeping existing .env"; else cp .env.example .env; echo "Created .env; check MLflow and model settings before starting."; fi

# Start the API and drawing app together; Ctrl+C stops the frontend only.
app device="cpu":
    @just api-up "$1"
    @just web

# Build the CLI runtime image (cpu or gpu).
build device="cpu":
    case "$1" in cpu) docker compose build backend ;; cuda|gpu) docker compose -f compose.yaml -f compose.gpu.yaml build backend ;; *) echo "Device must be cpu or gpu" >&2; exit 1 ;; esac

# Predict an image mounted under /inputs (cpu or gpu).
run image device="cpu":
    case "$2" in cpu) docker compose run --rm backend --device cpu "$1" ;; cuda|gpu) docker compose -f compose.yaml -f compose.gpu.yaml run --build --rm backend --device cuda "$1" ;; *) echo "Device must be cpu or gpu" >&2; exit 1 ;; esac

# Start a persistent VS Code debug container (cpu or gpu).
debug-up device="cpu":
    case "$1" in cpu) docker compose up --build -d debug ;; cuda|gpu) docker compose -f compose.yaml -f compose.gpu.yaml up --build -d debug ;; *) echo "Device must be cpu or gpu" >&2; exit 1 ;; esac

# Stop the debug container.
debug-down:
    docker compose stop debug

# Open a shell in the running debug container.
bash:
    docker compose exec debug bash

# Predict an image after VS Code attaches on port 5678.
debug image device="cpu":
    case "$2" in cpu) device=cpu ;; cuda|gpu) device=cuda ;; *) echo "Device must be cpu or gpu" >&2; exit 1 ;; esac; docker compose exec debug /app/.venv/bin/python -X frozen_modules=off -m debugpy --listen 0.0.0.0:5678 --wait-for-client /app/.venv/bin/vision-infer --device "$device" "$1"

# Start only the API in the background (cpu or gpu); use app for the drawing app too.
api-up device="cpu":
    case "$1" in cpu) docker compose up --build -d api ;; cuda|gpu) docker compose -f compose.yaml -f compose.gpu.yaml up --build -d api ;; *) echo "Device must be cpu or gpu" >&2; exit 1 ;; esac
    @echo "API starting at http://127.0.0.1:8000 (docs: http://127.0.0.1:8000/docs)."
    @echo "To open the drawing app, run 'just web' in another terminal, then visit http://localhost:5173 (or the URL printed by Vite)."
    @echo "Check readiness: just api-health | Follow startup logs: just api-logs"

# Start the drawing app; keep this terminal running. Start the API with just api-up first.
web:
    cd frontend && npm ci && npm run dev

# Stop only the API; stop the frontend with Ctrl+C in its terminal.
api-down:
    docker compose stop api

# Follow API logs; Ctrl+C stops following without stopping the API.
api-logs:
    docker compose logs --tail 50 --follow api

# Check API readiness and CUDA availability (requires host curl).
api-health:
    curl --fail --show-error --silent --max-time 10 http://127.0.0.1:8000/health
    @echo

# Show Docker services; use api-health to check model readiness.
status:
    docker compose ps

# Print local URLs; these do not start services. Vite may select another free port.
urls:
    @echo "Drawing app: http://localhost:5173 (start with just web; use Vite's printed URL if the port is busy)"
    @echo "API docs:    http://127.0.0.1:8000/docs"
    @echo "API health:  http://127.0.0.1:8000/health"
    @echo "Run the browser on the same computer as the servers, or forward ports 5173 and 8000."

# Install frontend dependencies and build frontend/dist for deployment.
web-build:
    cd frontend && npm ci && npm run build

# Build the CPU test image and run backend tests without MLflow.
test:
    docker compose run --build --rm tests

# Check backend Ruff lint, formatting, and MyPy (build with just test first).
check:
    docker compose run --rm tests uv run --locked --extra cpu ruff check .
    docker compose run --rm tests uv run --locked --extra cpu ruff format --check .
    docker compose run --rm tests uv run --locked --extra cpu mypy
