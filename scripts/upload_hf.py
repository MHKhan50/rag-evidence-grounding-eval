"""Upload the model replies to a Hugging Face dataset repository. Needs a token from `hf auth login` (stored
locally by the CLI; never put it in this file)."""
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = sys.argv[1]
root = Path(__file__).resolve().parent.parent
api = HfApi()
api.create_repo(REPO, repo_type="dataset", exist_ok=True)
api.upload_file(path_or_fileobj=str(root / "hf" / "README.md"), path_in_repo="README.md", repo_id=REPO, repo_type="dataset")
FOLDERS = [("results/raw", "replies"), ("results/ablation/raw", "ablation/replies"), ("results", "."), ("results/ablation", "ablation")]
for folder, dest in FOLDERS:
    pattern = ["*.jsonl"] if folder.endswith("raw") else ["summary.json", "summary.md"]   # no duplicate copies
    api.upload_folder(folder_path=str(root / folder), path_in_repo=dest, repo_id=REPO, repo_type="dataset",
                      allow_patterns=pattern)
print("https://huggingface.co/datasets/" + REPO)
