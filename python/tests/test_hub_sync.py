import hashlib
import sqlite3

from zai_hub.sync import (
    Roots,
    changed,
    git_blob_sha1,
    local_files,
    run_patterns,
    selected,
    snapshot_metrics,
)


def make_volumes(tmp_path):
    roots = Roots(tmp_path / "checkpoints", tmp_path / "runs", tmp_path / "data")
    for rel in (
        "checkpoints/human/run-a/latest.pt",
        "checkpoints/zombie/run-a/latest.pt",
        "checkpoints/league/run-a/pool/zombie/z0001.pt",
        "checkpoints/league/run-b/league.pt",
        "runs/run-a/human/events.out",
        "data/metrics.db",
        "data/metrics.db-wal",
        "data/models/run-a-human.onnx",
        "data/models/run-b-human.onnx",
        "data/replays/run-a-it000001-e0.json",
        "data/leagues/run-a/arena.json",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode())
    return roots


def test_local_files_map_the_volumes_onto_the_repository_layout(tmp_path):
    roots = make_volumes(tmp_path)
    files = local_files(roots, None)
    assert "human/run-a/latest.pt" in files
    assert "league/run-a/pool/zombie/z0001.pt" in files
    assert "runs/run-a/human/events.out" in files
    assert "data/metrics.db" in files
    assert "data/metrics.db-wal" not in files
    for repo_path, path in files.items():
        assert roots.local(repo_path) == path


def test_run_filter_keeps_one_run_and_the_metrics_database(tmp_path):
    files = local_files(make_volumes(tmp_path), run_patterns(["run-a"]))
    assert "data/metrics.db" in files
    assert "data/models/run-a-human.onnx" in files
    assert "data/leagues/run-a/arena.json" in files
    assert not any("run-b" in p for p in files)
    assert selected("league/run-b/league.pt", run_patterns(["run-b"]))


def test_changed_compares_size_then_hash(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"hello")
    lfs = {"size": 5, "sha256": hashlib.sha256(b"hello").hexdigest(), "blob_id": "x"}
    assert changed(path, None)
    assert not changed(path, lfs)
    assert changed(path, {**lfs, "size": 6})
    assert changed(path, {**lfs, "sha256": "0" * 64})
    plain = {"size": 5, "sha256": None, "blob_id": git_blob_sha1(path)}
    assert not changed(path, plain)
    # `git hash-object` of a file holding "hello".
    assert plain["blob_id"] == "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"


def test_snapshot_metrics_copies_a_live_database(tmp_path):
    db = sqlite3.connect(tmp_path / "metrics.db")
    db.execute("pragma journal_mode=wal")
    db.execute("create table m (v integer)")
    db.execute("insert into m values (7)")
    db.commit()  # still open: the row may live in the WAL only
    copy = snapshot_metrics(tmp_path / "metrics.db", tmp_path / "copy.db")
    assert sqlite3.connect(copy).execute("select v from m").fetchall() == [(7,)]
    db.close()
