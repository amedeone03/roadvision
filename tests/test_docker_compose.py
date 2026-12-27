"""Static checks for the local Docker Compose stack (no daemon required)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from backend import settings

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_PATH = ROOT / "docker-compose.yml"
AZURE_COMPOSE_PATH = ROOT / "docker-compose.azure.yml"
NGINX_PATH = ROOT / "docker" / "nginx.conf"
ENV_EXAMPLE = ROOT / ".env.example"
ENV_AZURE_EXAMPLE = ROOT / ".env.azure.example"


@pytest.fixture(scope="module")
def compose() -> dict:
    assert COMPOSE_PATH.is_file()
    data = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_compose_defines_three_services(compose):
    services = compose["services"]
    assert set(services) == {"api", "worker", "frontend"}


def test_shared_volume_paths_match_settings(compose):
    for name in ("api", "worker"):
        env = compose["services"][name]["environment"]
        assert env["ROADVISION_UPLOAD_DIR"] == "/data/uploads"
        assert env["ROADVISION_API_DATA_DIR"] == "/data/api"
        assert env["ROADVISION_JOB_OUTPUT_DIR"] == "/data/jobs"
        mounts = compose["services"][name]["volumes"]
        assert "uploads_data:/data/uploads" in mounts
        assert "api_data:/data/api" in mounts
        assert "jobs_data:/data/jobs" in mounts


def test_worker_uses_cpu_and_models_volume(compose):
    worker = compose["services"]["worker"]
    assert "${ROADVISION_WORKER_DEVICE:-cpu}" in str(worker["environment"]["ROADVISION_WORKER_DEVICE"])
    assert "models_data:/models" in worker["volumes"]
    assert worker["build"]["dockerfile"] == "docker/Dockerfile.worker"


def test_frontend_proxies_and_localhost_bind(compose):
    frontend = compose["services"]["frontend"]
    ports = frontend["ports"]
    assert ports == ["127.0.0.1:${ROADVISION_PORT:-8080}:80"]
    assert frontend["build"]["dockerfile"] == "docker/Dockerfile.frontend"
    # API must not publish host ports.
    assert "ports" not in compose["services"]["api"]
    assert "ports" not in compose["services"]["worker"]
    assert compose["services"]["api"].get("expose") == ["8000"]


def test_no_privileged_or_docker_socket(compose):
    text = COMPOSE_PATH.read_text(encoding="utf-8")
    assert "privileged:" not in text
    assert "docker.sock" not in text
    for service in compose["services"].values():
        assert not service.get("privileged")
        for mount in service.get("volumes", []):
            assert "docker.sock" not in str(mount)


def test_required_env_example_keys():
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    for key in (
        "ROADVISION_PORT",
        "ROADVISION_MAX_UPLOAD_BYTES",
        "ROADVISION_WORKER_DEVICE",
        "ROADVISION_WORKER_POLL_SECONDS",
        "ROADVISION_WORKER_JOB_TIMEOUT_SECONDS",
        "ROADVISION_PACKAGING_TIMEOUT_SECONDS",
        "ROADVISION_RETENTION_DAYS",
        "ROADVISION_ADMIN_USERNAME",
        "ROADVISION_ADMIN_PASSWORD_HASH",
        "ROADVISION_SESSION_SECRET",
        "ROADVISION_SECURE_COOKIES",
        "ROADVISION_TRUSTED_ORIGINS",
        "ROADVISION_MAX_ACTIVE_JOBS",
        "ROADVISION_MAX_STORAGE_BYTES",
    ):
        assert key in text
    assert "Do NOT escape dollars as $$" in text
    assert "env_file" in text


def test_compose_loads_auth_secrets_via_env_file(compose):
    api = compose["services"]["api"]
    env_file = api.get("env_file")
    assert env_file, "api must load .env via env_file for Argon2 hashes"
    # Accept string or list forms used by Compose YAML.
    if isinstance(env_file, list):
        assert any(
            (item == ".env")
            or (isinstance(item, dict) and item.get("path") == ".env")
            or (isinstance(item, str) and item.endswith(".env"))
            for item in env_file
        )
    else:
        assert env_file == ".env" or str(env_file).endswith(".env")
    env = api.get("environment") or {}
    # Critical: do not re-interpolate the hash through ${ROADVISION_ADMIN_PASSWORD_HASH}.
    joined = "\n".join(f"{k}: {v}" for k, v in env.items())
    assert "ROADVISION_ADMIN_PASSWORD_HASH: ${ROADVISION_ADMIN_PASSWORD_HASH" not in joined
    assert "ROADVISION_SESSION_SECRET: ${ROADVISION_SESSION_SECRET" not in joined


def test_azure_compose_overlay_keeps_localhost_and_limits():
    assert AZURE_COMPOSE_PATH.is_file()
    data = yaml.safe_load(AZURE_COMPOSE_PATH.read_text(encoding="utf-8"))
    services = data["services"]
    assert set(services) >= {"api", "worker", "frontend"}
    # Must not publish the UI on all interfaces.
    ports = services["frontend"]["ports"]
    assert any(str(p).startswith("127.0.0.1:") for p in ports)
    for name in ("api", "worker", "frontend"):
        assert "mem_limit" in services[name]
    worker_env = services["worker"].get("environment") or {}
    assert worker_env.get("ROADVISION_WORKER_DEVICE") == "cpu"
    # A small VM is too slow for the default model on long videos.
    assert worker_env.get("ROADVISION_DETECTOR") == "${ROADVISION_DETECTOR:-nano-640}"
    api_env = services["api"].get("environment") or {}
    assert "ROADVISION_MAX_ACTIVE_JOBS" in api_env
    text = AZURE_COMPOSE_PATH.read_text(encoding="utf-8")
    assert "0.0.0.0:" not in text
    assert ENV_AZURE_EXAMPLE.is_file()
    azure_env = ENV_AZURE_EXAMPLE.read_text(encoding="utf-8")
    assert "ROADVISION_ADMIN_PASSWORD_HASH" in azure_env
    assert "Do NOT escape dollars as $$" in azure_env


def test_compose_interpolation_must_not_eat_argon2_prefix():
    """Regression: ${HASH} re-interpolation turns $argon2id into an empty var."""

    sample = "$argon2id$v=19$m=65536,t=3,p=4$salt$hash"
    # Simulate the broken Compose pass that expands $argon2id as empty.
    broken = sample.replace("$argon2id", "", 1)
    assert sample.startswith("$argon2id$")
    assert not broken.startswith("$argon2id$")
    assert len(broken) == len(sample) - len("$argon2id")
    # Source of truth: compose file must not re-declare the hash via ${...}.
    text = COMPOSE_PATH.read_text(encoding="utf-8")
    assert "env_file:" in text
    # Ignore YAML comments that document the anti-pattern.
    code_lines = [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    code = "\n".join(code_lines)
    assert "${ROADVISION_ADMIN_PASSWORD_HASH" not in code
    assert "${ROADVISION_SESSION_SECRET" not in code


def test_nginx_reverse_proxy_config():
    text = NGINX_PATH.read_text(encoding="utf-8")
    assert "proxy_pass http://api:8000/api/" in text
    assert "proxy_pass http://api:8000/health" in text
    assert "proxy_set_header Range $http_range" in text
    assert "proxy_set_header Cookie $http_cookie" in text
    assert "proxy_buffering off" in text
    assert "client_max_body_size" in text
    assert "X-Frame-Options" in text


def test_dockerfiles_and_ignore_exist():
    assert (ROOT / "docker" / "Dockerfile.api").is_file()
    assert (ROOT / "docker" / "Dockerfile.worker").is_file()
    assert (ROOT / "docker" / "Dockerfile.frontend").is_file()
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in ("data/uploads", "data/api", "runs", "*.pt", ".venv", "evaluation/local"):
        assert pattern in ignore


def test_worker_dockerfile_installs_cpu_torch_and_ffmpeg():
    text = (ROOT / "docker" / "Dockerfile.worker").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in text
    assert "ffmpeg" in text
    assert "torch==2.15.0" in text
    assert "torchvision==0.29.2" in text


def test_api_dockerfile_excludes_torch():
    text = (ROOT / "docker" / "Dockerfile.api").read_text(encoding="utf-8")
    assert "torch" not in text.lower()
    assert "ultralytics" not in text.lower()
    req = (ROOT / "docker" / "requirements-api.txt").read_text(encoding="utf-8")
    assert "torch" not in req
    assert "ultralytics" not in req
    assert "opencv-python-headless" in req


def test_missing_model_handled_by_entrypoint():
    script = (ROOT / "docker" / "entrypoint-worker.sh").read_text(encoding="utf-8")
    assert "MODEL=/models/$MODEL_FILE" in script
    # The entrypoint must provide exactly the models that the worker can ask for.
    provided = re.findall(r"^  ([a-z]+-\d+)\)\n    MODEL_FILE=(\S+)\n    MODEL_SHA256=[0-9a-f]{64}$", script, re.M)
    assert dict(provided) == {name: model for name, (model, _size) in settings.DETECTORS.items()}
    assert f"ROADVISION_DETECTOR:-{settings.DETECTOR}" in script
    # The download must be checked before anything loads it.
    assert "sha256sum -c" in script
    assert "YOLO(" not in script


def test_worker_health_check_is_the_same_everywhere(compose):
    command = ["python", "-m", "backend.worker_health"]
    assert compose["services"]["worker"]["healthcheck"]["test"] == ["CMD", *command]
    dockerfile = (ROOT / "docker" / "Dockerfile.worker").read_text(encoding="utf-8")
    assert f"CMD {json.dumps(command)}" in dockerfile


@pytest.mark.parametrize(
    "filename",
    ["Dockerfile.api", "Dockerfile.worker", "Dockerfile.frontend", "nginx.conf"],
)
def test_docker_assets_are_non_empty(filename):
    path = ROOT / "docker" / filename
    assert path.stat().st_size > 50
