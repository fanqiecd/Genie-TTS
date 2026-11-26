import os
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient

# Ensure test_issue_fixes sets up dummy GenieData before importing genie_tts
import test_issue_fixes  # noqa: F401

from genie_tts import Internal, PredefinedCharacter, Server  # noqa: E402
from genie_tts.Core import Resources  # noqa: E402
from genie_tts.ModelManager import model_manager  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDockerDeploymentArtifacts:
    def test_pyproject_and_requirements_use_platform_specific_korean_mecab(self):
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        deps = pyproject["project"]["dependencies"]
        assert "eunjeon" not in deps
        assert any("eunjeon" in d and "sys_platform == 'win32'" in d for d in deps)
        assert any("python-mecab-ko" in d and "sys_platform != 'win32'" in d for d in deps)

        reqs = [
            line.strip()
            for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert "eunjeon" not in reqs
        assert any("eunjeon" in r and "sys_platform == 'win32'" in r for r in reqs)
        assert any("python-mecab-ko" in r and "sys_platform != 'win32'" in r for r in reqs)

    def test_dockerfile_structure_and_runtime_essentials(self):
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "AS builder" in dockerfile
        assert "AS runtime" in dockerfile
        assert "COPY --from=builder /opt/venv /opt/venv" in dockerfile
        assert "libsndfile1" in dockerfile
        assert "libgomp1" in dockerfile
        assert "GENIE_AUTO_DOWNLOAD=1" in dockerfile
        assert "GENIE_NO_SYMLINKS=1" in dockerfile
        assert "HEALTHCHECK" in dockerfile
        assert "/health" in dockerfile
        assert 'ENTRYPOINT ["python", "-m", "genie_tts.Server"]' in dockerfile
        assert "MALLOC_ARENA_MAX=2" in dockerfile
        assert "GENIE_MEMORY_PROFILE=low" in dockerfile
        assert "ARG GENIE_LANGS=all" in dockerfile
        assert "onnx/backend/test" in dockerfile

    def test_docker_compose_yaml_valid_and_safe(self):
        compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        assert "services" in compose
        svc = compose["services"]["genie-tts"]
        assert svc["build"]["dockerfile"] == "Dockerfile"
        assert any(":8000" in p for p in svc["ports"])
        env = svc["environment"]
        assert env["GENIE_DATA_DIR"] == "/app/GenieData"
        assert env["GENIE_CHARACTER_MODELS_DIR"] == "/app/CharacterModels"
        assert env["HF_ENDPOINT"] != ""
        assert "OMP_NUM_THREADS" not in env  # Avoid empty string warning in libgomp
        assert "MALLOC_ARENA_MAX" in env
        assert "GENIE_MEMORY_PROFILE" in env
        vols = svc["volumes"]
        for mount in ["/app/GenieData", "/app/CharacterModels", "/app/ReferenceAudios", "/app/Output", "/app/hf_cache"]:
            assert any(v.endswith(f":{mount}") for v in vols)
        assert "healthcheck" in svc

        lite = yaml.safe_load((REPO_ROOT / "docker-compose.lite.yml").read_text(encoding="utf-8"))
        lite_svc = lite["services"]["genie-tts"]
        assert ":slim" in lite_svc["image"]
        assert lite_svc["environment"]["GENIE_MEMORY_PROFILE"] == "low"
        assert lite_svc["environment"]["MALLOC_ARENA_MAX"] == "2"

    def test_dockerignore_and_env_example_exist(self):
        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        for excluded in [".git/", "GenieData/", "CharacterModels/", ".venv/", ".env"]:
            assert excluded in dockerignore
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        assert "HF_ENDPOINT=https://hf-mirror.com" in env_example
        assert "GENIE_DOWNLOAD_ROBERTA=1" in env_example
        assert "GENIE_MEMORY_PROFILE=low" in env_example
        assert "GENIE_IDLE_UNLOAD_SECONDS=300" in env_example

    def test_github_docker_publish_workflow_valid(self):
        wf_path = REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
        assert wf_path.is_file()
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert wf["env"]["REGISTRY"] == "ghcr.io"
        job = wf["jobs"]["build-and-push"]
        assert job["permissions"]["packages"] == "write"
        build_step = next(s for s in job["steps"] if "docker/build-push-action" in s.get("uses", ""))
        assert "linux/amd64,linux/arm64" in build_step["with"]["platforms"]
        slim_job = wf["jobs"]["build-and-push-slim"]
        assert slim_job["permissions"]["packages"] == "write"
        slim_build = next(s for s in slim_job["steps"] if "docker/build-push-action" in s.get("uses", ""))
        assert "GENIE_LANGS=zh,en" in slim_build["with"]["build-args"]


class TestDockerServerAndDownloadHooks:
    def test_health_and_load_predefined_character_endpoints(self, monkeypatch):
        model_manager.remove_all_character()
        model_manager.character_model_paths["mika"] = "/app/CharacterModels/v2ProPlus/mika/tts_models"

        client = TestClient(Server.app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "loaded_characters": ["mika"]}

        # Unknown predefined character -> 404
        resp_404 = client.post("/load_predefined_character", json={"character_name": "nonexistent_chara"})
        assert resp_404.status_code == 404

        # Valid alias -> delegates to Internal.load_predefined_character
        called = []
        monkeypatch.setattr(Internal, "load_predefined_character", lambda character_name: called.append(character_name))
        resp_ok = client.post("/load_predefined_character", json={"character_name": "圣园未花"})
        assert resp_ok.status_code == 200
        assert resp_ok.json()["character_name"] == "mika"
        assert called == ["圣园未花"]

    def test_preload_characters_from_env(self, monkeypatch):
        loaded = []
        monkeypatch.setenv("GENIE_PRELOAD_CHARACTERS", "mika, feibi , ")
        monkeypatch.setattr(Internal, "load_predefined_character", lambda name: loaded.append(name))
        Server._preload_characters_from_env()
        assert loaded == ["mika", "feibi"]

    def test_download_genie_data_respects_custom_dir_no_symlinks_and_roberta_toggle(self, tmp_path, monkeypatch):
        target_data_dir = tmp_path / "custom_mount" / "GenieData"
        monkeypatch.setattr(Resources, "GENIE_DATA_DIR", str(target_data_dir))
        monkeypatch.setenv("GENIE_NO_SYMLINKS", "1")
        monkeypatch.setenv("GENIE_DOWNLOAD_ROBERTA", "0")

        snap_calls = []
        roberta_calls = []
        monkeypatch.setattr(Resources, "snapshot_download", lambda **kwargs: snap_calls.append(kwargs))
        monkeypatch.setattr(Resources, "download_roberta_data", lambda *a, **kw: roberta_calls.append((a, kw)))

        Resources.download_genie_data()

        assert len(snap_calls) == 1
        assert os.path.normpath(snap_calls[0]["local_dir"]) == os.path.normpath(str(tmp_path / "custom_mount"))
        assert snap_calls[0]["local_dir_use_symlinks"] is False
        assert roberta_calls == []

    def test_download_chara_respects_character_models_dir_and_no_symlinks(self, tmp_path, monkeypatch):
        models_dir = tmp_path / "CharacterModels"
        monkeypatch.setenv("GENIE_CHARACTER_MODELS_DIR", str(models_dir))
        monkeypatch.setenv("GENIE_NO_SYMLINKS", "1")

        snap_calls = []
        monkeypatch.setattr(PredefinedCharacter, "snapshot_download", lambda **kwargs: snap_calls.append(kwargs))

        out_dir = PredefinedCharacter.download_chara("mika")
        assert os.path.normpath(out_dir) == os.path.normpath(str(models_dir / "v2ProPlus" / "mika"))
        assert len(snap_calls) == 1
        assert os.path.normpath(snap_calls[0]["local_dir"]) == os.path.normpath(str(tmp_path))
        assert snap_calls[0]["local_dir_use_symlinks"] is False
