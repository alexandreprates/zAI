"""Versions the project's models and training data on the Hugging Face Hub.

The Hub repository mirrors the three Docker volumes: `human/`, `zombie/` and `league/` are
`/checkpoints`, `runs/` is `/runs` (TensorBoard) and `data/` is the server's `/data` (metrics
database, ONNX models, replays, league reports). `push` uploads what is new or changed as one
commit (it never deletes remote files); `pull` restores the volumes from a revision.

    python -m zai_hub.sync push [--run RUN_ID ...] [--tag TAG] [--dry-run]
    python -m zai_hub.sync pull [--run RUN_ID ...] [--revision REV] [--force]

Run through `make hf-push` / `make hf-pull`, which start the `hf` container with the volumes
mounted and the token of `hf auth login` in `HF_TOKEN`.
"""

import argparse
import fnmatch
import hashlib
import os
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO = "alexandreprates/zAI-checkpoints"
CARD = Path(__file__).with_name("MODEL_CARD.md")
METRICS_DB = "data/metrics.db"
# SQLite sidecars and files a trainer is still writing.
IGNORED = ("data/metrics.db-*", "*.tmp", "*.lock", "*/.cache/*", ".cache/*")


@dataclass(frozen=True)
class Roots:
    """Where the volumes are mounted."""

    checkpoints: Path = Path(os.environ.get("ZAI_CHECKPOINT_DIR", "/checkpoints"))
    runs: Path = Path(os.environ.get("ZAI_RUNS_DIR", "/runs"))
    data: Path = Path(os.environ.get("ZAI_DATA_DIR", "/data"))

    def local(self, repo_path: str) -> Path:
        """Local file of a repository path."""
        head, _, rest = repo_path.partition("/")
        if head == "runs":
            return self.runs / rest
        if head == "data":
            return self.data / rest
        return self.checkpoints / repo_path


def run_patterns(run_ids: list[str]) -> list[str] | None:
    """Repository globs of the given runs (None: everything).

    The metrics database holds every run, so it always goes along.
    """
    if not run_ids:
        return None
    out = [METRICS_DB]
    for r in run_ids:
        out += [f"human/{r}/*", f"zombie/{r}/*", f"league/{r}/*", f"runs/{r}/*"]
        out += [f"data/leagues/{r}/*", f"data/models/{r}-*", f"data/replays/{r}-*"]
    return out


def selected(repo_path: str, patterns: list[str] | None) -> bool:
    if any(fnmatch.fnmatch(repo_path, p) for p in IGNORED):
        return False
    return patterns is None or any(fnmatch.fnmatch(repo_path, p) for p in patterns)


def local_files(roots: Roots, patterns: list[str] | None) -> dict[str, Path]:
    """Repository path -> local file, for every selected file of the volumes."""
    out: dict[str, Path] = {}
    for prefix, root in (("", roots.checkpoints), ("runs/", roots.runs), ("data/", roots.data)):
        if not root.is_dir():
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            repo_path = prefix + path.relative_to(root).as_posix()
            if selected(repo_path, patterns):
                out[repo_path] = path
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def changed(path: Path, remote: dict | None) -> bool:
    """Whether a local file differs from its remote entry (`size`, `sha256` or `blob_id`)."""
    if remote is None or remote["size"] != path.stat().st_size:
        return True
    if remote.get("sha256"):
        return sha256(path) != remote["sha256"]
    return git_blob_sha1(path) != remote["blob_id"]


def snapshot_metrics(db: Path, to: Path) -> Path:
    """Consistent copy of the SQLite database a running server may be writing."""
    src = sqlite3.connect(db)
    dst = sqlite3.connect(to)
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    return to


def remote_files(api, repo: str, revision: str | None) -> dict[str, dict]:
    out = {}
    for item in api.list_repo_tree(repo, recursive=True, revision=revision):
        if hasattr(item, "size"):
            lfs = getattr(item, "lfs", None)
            out[item.path] = {
                "size": item.size,
                "sha256": lfs.sha256 if lfs else None,
                "blob_id": item.blob_id,
            }
    return out


def push(args: argparse.Namespace) -> int:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    roots = Roots()
    files = local_files(roots, run_patterns(args.run))
    with tempfile.TemporaryDirectory() as tmp:
        if METRICS_DB in files:
            files[METRICS_DB] = snapshot_metrics(files[METRICS_DB], Path(tmp) / "metrics.db")
        if CARD.is_file():
            files["README.md"] = CARD
        remote = remote_files(api, args.repo, None)
        todo = {p: f for p, f in files.items() if changed(f, remote.get(p))}
        size = sum(f.stat().st_size for f in todo.values())
        print(f"{len(files)} local files, {len(todo)} new or changed ({size / 1e6:.1f} MB)")
        for p in sorted(todo):
            print(f"  {p}")
        if args.dry_run or not todo:
            return 0
        scope = ", ".join(args.run) if args.run else "all runs"
        commit = api.create_commit(
            args.repo,
            [CommitOperationAdd(p, str(f)) for p, f in sorted(todo.items())],
            commit_message=f"Sync {scope} from zAI {os.environ.get('ZAI_REVISION', 'unknown')}",
        )
    print(f"pushed {commit.oid} {commit.commit_url}")
    if args.tag:
        api.create_tag(args.repo, tag=args.tag, revision=commit.oid)
        print(f"tagged {args.tag}")
    return 0


def pull(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    roots = Roots()
    patterns = run_patterns(args.run)
    with tempfile.TemporaryDirectory(dir=roots.checkpoints) as tmp:
        snapshot_download(args.repo, revision=args.revision, allow_patterns=patterns, local_dir=tmp)
        copied = kept = 0
        for path in sorted(p for p in Path(tmp).rglob("*") if p.is_file()):
            repo_path = path.relative_to(tmp).as_posix()
            if repo_path in ("README.md", ".gitattributes") or not selected(repo_path, None):
                continue
            target = roots.local(repo_path)
            if target.exists() and not args.force:
                kept += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    print(f"restored {copied} files, kept {kept} existing ones (use --force to overwrite)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("push", push), ("pull", pull)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--repo", default=os.environ.get("ZAI_HF_REPO", DEFAULT_REPO))
        p.add_argument("--run", action="append", default=[], help="only this run id (repeatable)")
    sub.choices["push"].add_argument("--tag", help="tag the pushed commit")
    sub.choices["push"].add_argument("--dry-run", action="store_true")
    sub.choices["pull"].add_argument("--revision", help="commit, tag or branch (default: main)")
    sub.choices["pull"].add_argument("--force", action="store_true", help="overwrite local files")
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
