import os
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import hf_hub_download, snapshot_download

from utils import get_data_dir


MODELS = {
    "nvidia/parakeet-tdt-0.6b-v2": "parakeet-tdt-0.6b-v2.nemo",
    "nvidia/parakeet-tdt-0.6b-v3": "parakeet-tdt-0.6b-v3.nemo",
    "ibm-granite/granite-speech-5.0-470m-turboctc": None,
    "Qwen/Qwen3-ASR-0.6B-hf": None,
    "Qwen/Qwen3-ASR-1.7B-hf": None,
    "CohereLabs/cohere-transcribe-2.0": None,
    "CohereLabs/cohere-transcribe-2.0-nano": None,
}

SNAPSHOT_REQUIRED_FILES = {
    "ibm-granite/granite-speech-5.0-470m-turboctc": (
        "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    ),
    "Qwen/Qwen3-ASR-0.6B-hf": (
        "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    ),
    "Qwen/Qwen3-ASR-1.7B-hf": (
        "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    ),
    "CohereLabs/cohere-transcribe-2.0": (
        "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
    ),
    "CohereLabs/cohere-transcribe-2.0-nano": (
        "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
        "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
    ),
}

REVISIONS = {
    "ibm-granite/granite-speech-5.0-470m-turboctc": "1dd23f46f6d4e6eae2531982ba2e33220086dd97",
    "Qwen/Qwen3-ASR-0.6B-hf": "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c",
    "Qwen/Qwen3-ASR-1.7B-hf": "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
    "CohereLabs/cohere-transcribe-2.0": "48365bd792a8542f8a833ee468c261106a9dc80d",
    "CohereLabs/cohere-transcribe-2.0-nano": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
}


def get_models_dir() -> Path:
    return Path(get_data_dir()) / "models"


def migrate_legacy_models() -> tuple[list[str], list[str]]:
    legacy = Path(__file__).parent / "models"
    target = get_models_dir()
    moved, left = [], []
    if not legacy.is_dir() or legacy.resolve() == target.resolve():
        return moved, left
    for org_dir in [d for d in legacy.iterdir() if d.is_dir()]:
        for model_dir in [d for d in org_dir.iterdir() if d.is_dir()]:
            name = f"{org_dir.name}/{model_dir.name}"
            dest = target / org_dir.name / model_dir.name
            if dest.exists():
                left.append(name)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(model_dir, dest)
                moved.append(name)
            except OSError:
                left.append(name)
        try:
            org_dir.rmdir()
        except OSError:
            pass
    try:
        legacy.rmdir()
    except OSError:
        pass
    return moved, left


def is_snapshot_complete(repo_id: str, path: Path) -> bool:
    required = SNAPSHOT_REQUIRED_FILES.get(repo_id, ("config.json",))
    return path.is_dir() and all((path / name).is_file() for name in required)


def get_local_model_path(repo_id: str):
    if repo_id not in MODELS:
        return None
    org, name = repo_id.split("/", 1)
    filename = MODELS[repo_id]
    if filename:
        return get_models_dir() / org / name / filename
    return get_models_dir() / org / name


def find_local_model(repo_id: str):
    path = get_local_model_path(repo_id)
    if path is None:
        return None
    filename = MODELS.get(repo_id)
    if filename:
        if path.is_file():
            return str(path)
    else:
        if is_snapshot_complete(repo_id, path):
            return str(path)
    return None


def download_model(repo_id: str) -> str:
    if repo_id not in MODELS:
        raise ValueError(f"Unknown model: {repo_id}")

    filename = MODELS[repo_id]
    local_path = get_local_model_path(repo_id)

    if filename:
        if local_path.is_file():
            size_mb = local_path.stat().st_size / 1024 / 1024
            print(f"Model already exists: {local_path} ({size_mb:.1f} MB)")
            return str(local_path)

        local_dir = local_path.parent
        local_dir.mkdir(parents=True, exist_ok=True)

        print(f"Downloading {repo_id}/{filename} to {local_dir}")
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
            revision=REVISIONS.get(repo_id),
        )

        if local_path.is_file():
            size_mb = local_path.stat().st_size / 1024 / 1024
            print(f"Model cached at: {local_path} ({size_mb:.1f} MB)")
            return str(local_path)
        raise RuntimeError(f"Download completed but file not found at {local_path}")

    if is_snapshot_complete(repo_id, local_path):
        print(f"Model already exists: {local_path}")
        return str(local_path)

    local_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {repo_id} to {local_path}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_path),
        revision=REVISIONS.get(repo_id),
    )

    if is_snapshot_complete(repo_id, local_path):
        print(f"Model cached at: {local_path}")
        return str(local_path)
    raise RuntimeError(f"Download completed but required files are missing at {local_path}")


if __name__ == "__main__":
    model_id = sys.argv[1] if len(sys.argv) > 1 else "nvidia/parakeet-tdt-0.6b-v2"
    try:
        path = download_model(model_id)
        print(f"Success: {path}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
