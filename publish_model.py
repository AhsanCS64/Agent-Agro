from huggingface_hub import HfApi, CommitOperationAdd
from model import LOCAL, ROOT, load_model

if __name__ == "__main__":
    api = HfApi()
    repo = api.whoami()["name"] + "/agent-agro"
    load_model()
    api.create_repo(repo, private=True, exist_ok=False)
    files = {"agent-agro.pth": LOCAL, "model.py": ROOT / "model.py",
             "README.md": ROOT / "MODEL_CARD.md"}
    api.create_commit(repo, operations=[
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in files.items()], commit_message="Add Agent Agro satellite classifier")
    load_model(repo)
    print("Verified", repo)
