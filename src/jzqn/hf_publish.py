"""Hugging Face Hub dataset publisher (`data/`, `exports/`, Dataset Card, and license docs)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from jzqn.exporter import verify_export_bundle


def publish_to_huggingface(
    *,
    repo_root: Path,
    artifact_dir: Path,
    hf_repo_id: str,
    private: bool = False,
    commit_message: str = "Publish Japanese Zero-Query Next-Word Bigram & Trigram dataset",
    dry_run: bool = False,
) -> str:
    """Verify exported artifacts and upload a self-contained bundle to Hugging Face Datasets."""
    manifest = verify_export_bundle(artifact_dir)

    required_docs = ("README.md", "LICENSE", "LICENSE-DATA.md", "NOTICE.md")
    for doc_name in required_docs:
        if not (repo_root / doc_name).is_file():
            raise FileNotFoundError(f"Missing required repository document: {repo_root / doc_name}")

    if dry_run:
        return (
            f"[DRY-RUN] Verified bundle ready for hf://datasets/{hf_repo_id} "
            f"(full={manifest['tracks']['full']}, permissive={manifest['tracks']['permissive']})"
        )

    api = HfApi()
    api.create_repo(
        repo_id=hf_repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="jzqn-hf-stage-") as tmp_str:
        stage = Path(tmp_str)
        for doc_name in required_docs:
            shutil.copy2(repo_root / doc_name, stage / doc_name)
        shutil.copytree(artifact_dir / "data", stage / "data")
        shutil.copytree(artifact_dir / "exports", stage / "exports")

        commit_info = api.upload_folder(
            repo_id=hf_repo_id,
            repo_type="dataset",
            folder_path=str(stage),
            commit_message=commit_message,
        )
        return str(commit_info.commit_url)
