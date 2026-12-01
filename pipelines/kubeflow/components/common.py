"""Small runtime helpers shared by KFP component containers."""
import os
import subprocess
from pathlib import Path


def use_dvc_without_git() -> None:
    """Tell DVC to run without Git when the working directory is not a Git repository.

    The pipeline image is built without `.git` (see .dockerignore), and DVC refuses to run
    in that case ("not a git repository") unless `core.no_scm` is set. The setting goes into
    `.dvc/config.local`, which is git-ignored, so the committed DVC config is never changed.
    """
    if not Path(".git").exists():
        subprocess.run(["dvc", "config", "--local", "core.no_scm", "true"], check=True)


def configure_dvc_from_env() -> None:
    """Make DVC usable in a container and configure the remote from task-secret environment variables."""
    use_dvc_without_git()
    user, token = os.getenv("DAGSHUB_USER"), os.getenv("DAGSHUB_TOKEN")
    if not user and not token:
        return
    if not user or not token:
        raise RuntimeError("DAGSHUB_USER and DAGSHUB_TOKEN must both be provided to use the DVC remote.")
    for args in (
        ("remote", "modify", "origin", "--local", "auth", "basic"),
        ("remote", "modify", "origin", "--local", "user", user),
        ("remote", "modify", "origin", "--local", "password", token),
    ):
        subprocess.run(["dvc", *args], check=True)
