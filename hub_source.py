from urllib.parse import unquote, urlsplit

from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import EntryNotFoundError, HFValidationError
from huggingface_hub.utils import validate_repo_id

PUBLIC_REPO = "Archmage64/AgentAgro"
PUBLIC_FILE = "ai-capstone-pytorch-best-model-20250713.pth"
DEFAULT = "agent-agro.pth"


def parse_location(value):
    """Normalize a Hub model ID, repository page or checkpoint link."""
    value = value.strip().strip("\"'").strip()
    if value.startswith(("huggingface.co/", "hf.co/", "www.huggingface.co/")):
        value = "https://" + value
    url = urlsplit(value)
    if url.scheme or url.netloc:
        if url.scheme not in ("https", "http") or url.hostname not in (
            "huggingface.co", "www.huggingface.co", "hf.co"
        ):
            raise HFValidationError("Expected a Hugging Face model repository.")
    parts = unquote(url.path).strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "models":
        parts = parts[1:]
    repo = "/".join(parts[:2]).removesuffix(".git")
    validate_repo_id(repo)
    rest = parts[2:]
    revision = None
    if rest and rest[0] in ("blob", "resolve", "tree"):
        if len(rest) < 2:
            raise HFValidationError("Missing revision.")
        action, revision, *rest = rest
        if action == "tree":
            rest.append(DEFAULT)
    if any(p in ("", ".", "..") or "\\" in p or ":" in p for p in rest):
        raise HFValidationError("Invalid checkpoint path.")
    filename = "/".join(rest) or DEFAULT
    if not filename.lower().endswith((".pth", ".pt")):
        raise HFValidationError("Expected a PyTorch checkpoint or repository.")
    return repo, filename, revision


def download_checkpoint(value):
    repo, filename, revision = parse_location(value)
    if repo.lower() == PUBLIC_REPO.lower() and filename in (DEFAULT, PUBLIC_FILE):
        return hf_hub_download(PUBLIC_REPO, PUBLIC_FILE, revision=revision, token=False)
    try:
        return hf_hub_download(repo, filename, revision=revision)
    except EntryNotFoundError:
        if filename != DEFAULT:
            raise
        files = list_repo_files(repo, revision=revision)
        candidates = [f for f in files if f.lower().endswith((".pth", ".pt"))]
        for name in (DEFAULT, "ai-capstone-pytorch-best-model-20250713.pth",
                     "ai_capstone_pytorch_best_model_state_dict_downloaded.pth"):
            matches = [f for f in candidates if f.split("/")[-1] == name]
            if len(matches) == 1:
                candidates = matches
                break
        if len(candidates) != 1:
            raise
        return hf_hub_download(repo, candidates[0], revision=revision)
