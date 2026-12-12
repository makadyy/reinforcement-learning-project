"""Review fixes for the guided runtime: hash-bound promotion, cache invalidation,
two-robot guard, end-to-end live execution and the frontend API contract."""
import asyncio
import json
import os
import shutil

import pytest

from app.services import simulation as simulation_module
from app.services.guided_registry import (EXPERIMENTS_DIR, GUIDED_AGENT_ID, GuidedCheckpointError,
                                          GuidedRegistry, activate_checkpoint, checkpoint_identity,
                                          file_stamp)
from tests.test_guided_runtime import FT51B, FT51B_SHA, _copy_experiments, _service, _sha

ROBOTS = ("robot_1", "robot_2")


def _train_run(root, name, seed):
    from app.training.guided_rl import train
    run = root / "checkpoints" / name
    train(3, seed, str(run), log_every=1000)
    return run


def _dev_report(path, ckpt_dir, start=960000, n=200, identity="auto"):
    """A development-seed report shaped like guided_rl.evaluate() output."""
    level = {"n": n, "team_count": n, "robot_1_count": n, "robot_2_count": n,
             "team": 1.0, "robot_1": 1.0, "robot_2": 1.0}
    report = {"checkpoint": str(ckpt_dir), "seed_start": start, "episodes_per_level": n,
              "levels": {d: dict(level) for d in ("easy", "medium", "hard")}}
    if identity == "auto":
        report["checkpoint_identity"] = checkpoint_identity(str(ckpt_dir))
    elif identity is not None:
        report["checkpoint_identity"] = identity
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report))
    return path


def _manifest(root):
    return json.loads((root / "active_checkpoint.json").read_text())


# --- 1. promotion integrity -----------------------------------------------------------
def test_bound_dev_report_promotes_its_own_checkpoint(tmp_path):
    root = _copy_experiments(tmp_path)
    run_a = _train_run(root, "run_a", 11)
    report = _dev_report(root / "eval" / "dev_run_a.json", run_a)
    candidate = activate_checkpoint(str(run_a), str(report), experiments_dir=str(root))
    manifest = _manifest(root)
    assert manifest["checkpoint_id"] == "run_a" and candidate == manifest
    assert manifest["evaluation_kind"] == "development"
    assert manifest["sha256_by_robot"] == {r: _sha(run_a / f"expected_sarsa_{r}.npz") for r in ROBOTS}
    assert GuidedRegistry(str(root)).status()["available"]


def test_unrelated_successful_report_cannot_promote_other_checkpoint(tmp_path):
    root = _copy_experiments(tmp_path)
    run_a = _train_run(root, "run_a", 11)
    run_b = _train_run(root, "run_b", 12)
    report_for_a = _dev_report(root / "eval" / "dev_run_a.json", run_a)
    with pytest.raises(GuidedCheckpointError, match="different checkpoint"):
        activate_checkpoint(str(run_b), str(report_for_a), experiments_dir=str(root))
    assert _manifest(root)["checkpoint_id"] == "ft51b"
    assert not (root / ".active_checkpoint.json.candidate").exists()


@pytest.mark.parametrize("mutate", ["no_identity", "missing_robot_2_sha", "metadata_differs", "one_file_swapped"])
def test_promotion_rejects_missing_or_mismatched_binding(tmp_path, mutate):
    root = _copy_experiments(tmp_path)
    run_a = _train_run(root, "run_a", 11)
    identity = checkpoint_identity(str(run_a))
    if mutate == "no_identity":
        identity = None
    elif mutate == "missing_robot_2_sha":
        del identity["sha256_by_robot"]["robot_2"]
    elif mutate == "metadata_differs":
        identity["metadata_by_robot"]["robot_1"]["gamma"] = 0.5
    elif mutate == "one_file_swapped":
        identity["sha256_by_robot"]["robot_2"] = FT51B_SHA["robot_2"]
    report = _dev_report(root / "eval" / "dev.json", run_a, identity=identity)
    with pytest.raises(GuidedCheckpointError):
        activate_checkpoint(str(run_a), str(report), experiments_dir=str(root))
    assert _manifest(root)["checkpoint_id"] == "ft51b"


@pytest.mark.parametrize("start,n", [(990000, 500), (989900, 200), (950000, 200)])
def test_holdout_or_out_of_range_seeds_never_select_a_model(tmp_path, start, n):
    root = _copy_experiments(tmp_path)
    run_a = _train_run(root, "run_a", 11)
    report = _dev_report(root / "eval" / "dev.json", run_a, start=start, n=n)  # correctly bound
    with pytest.raises(GuidedCheckpointError, match="development-seed"):
        activate_checkpoint(str(run_a), str(report), experiments_dir=str(root))
    assert _manifest(root)["checkpoint_id"] == "ft51b"


def test_evaluate_writes_checkpoint_identity(tmp_path):
    from app.training.guided_rl import evaluate
    report = evaluate(FT51B, 960000, 2, levels=("easy",), workers=1)
    ident = report["checkpoint_identity"]
    assert ident["sha256_by_robot"] == FT51B_SHA
    assert ident == checkpoint_identity(FT51B)
    assert report["seed_split"] == "development"


def test_artifacts_hide_evaluation_bound_to_another_checkpoint(tmp_path):
    root = _copy_experiments(tmp_path)
    run_a = _train_run(root, "run_a", 11)
    bad = _dev_report(root / "eval" / "other.json", run_a)  # bound to run_a, not ft51b
    manifest = _manifest(root)
    manifest["evaluation_report_path"] = "eval/other.json"
    (root / "active_checkpoint.json").write_text(json.dumps(manifest))
    art = GuidedRegistry(str(root)).artifacts()
    assert art["evaluation"] is None and art["evaluation_binding"]["status"] == "rejected"
    assert art["status"] == "partial"
    assert bad.exists()


# --- 4. cache invalidation ------------------------------------------------------------
def test_cache_detects_change_even_when_mtime_is_restored(tmp_path):
    root = _copy_experiments(tmp_path)
    reg = GuidedRegistry(str(root))
    reg.load()
    npz = root / "checkpoints" / "ft51b" / "expected_sarsa_robot_2.npz"
    st = os.stat(npz)
    with open(npz, "ab") as stream:
        stream.write(b"\0")
    os.utime(npz, ns=(st.st_atime_ns, st.st_mtime_ns))  # same mtime, different size
    assert file_stamp(str(npz))[1] == st.st_size + 1
    with pytest.raises(GuidedCheckpointError):
        reg.load()
    assert not reg.status()["available"]


def test_cache_detects_same_size_rewrite_via_nanosecond_mtime(tmp_path):
    root = _copy_experiments(tmp_path)
    reg = GuidedRegistry(str(root))
    reg.load()
    npz = root / "checkpoints" / "ft51b" / "expected_sarsa_robot_1.npz"
    st = os.stat(npz)
    data = bytearray(npz.read_bytes())
    data[-1] ^= 0xFF
    npz.write_bytes(bytes(data))
    # Same size, mtime only 1 µs later (NTFS stores mtime in 100 ns ticks, so a 1 ns
    # shift would be rounded away by the filesystem itself).
    os.utime(npz, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    assert file_stamp(str(npz))[1] == st.st_size
    with pytest.raises(GuidedCheckpointError):
        reg.load()


# --- 4. one-robot guard -------------------------------------------------------------------
def test_guided_policy_requires_two_robots(monkeypatch, tmp_path):
    service = _service(monkeypatch, tmp_path)
    assert service.config["agent"] == GUIDED_AGENT_ID and service.config["num_robots"] == 2
    # ft51b is paired-only. A 1-robot request is refused unless a separately trained
    # and validated SOLO guided variant is registered; never a silent fallback.
    solo = service.registry.status(GUIDED_AGENT_ID, 1)
    if solo["available"]:
        assert solo["meta"]["encoder"] == "se-2.1-guided-solo" and solo["meta"]["checkpoint_id"] != "ft51b"
        return
    with pytest.raises(ValueError, match="VARIANT_UNAVAILABLE: .*solo"):
        asyncio.run(service.configure(num_robots=1))
    assert service.config["num_robots"] == 2
    service.config.update(agent="q_learning", num_robots=1)
    with pytest.raises(ValueError, match="VARIANT_UNAVAILABLE"):
        asyncio.run(service.configure(agent=GUIDED_AGENT_ID))
    assert service.config["agent"] == "q_learning"
    guided = next(a for a in service.agents_view() if a["id"] == GUIDED_AGENT_ID)
    assert guided["trained"] is False and "solo" in guided["reason"]
    assert guided["variants"]["2"]["available"] is True


# --- live guided execution ------------------------------------------------------------
def test_full_guided_episode_records_loaded_checkpoint(monkeypatch, tmp_path):
    service = _service(monkeypatch, tmp_path)
    service._new_episode()
    loaded = service.session_view()["loaded_policy"]
    assert loaded["agent"] == GUIDED_AGENT_ID and loaded["encoder"] == "se-2.1-guided"
    assert loaded["checkpoint_id"] == "ft51b" and loaded["sha256_by_robot"] == FT51B_SHA
    assert loaded["online_child"] is False
    start_episode = service.episode
    for _ in range(2000):
        asyncio.run(service._tick_locked())
        if service.last_episode is not None and service.last_episode.get("episode") == start_episode:
            break
    report = service.last_episode
    assert report is not None and report["agent"] == GUIDED_AGENT_ID
    assert report["policy"]["sha256_by_robot"] == FT51B_SHA

    from app.services.reporting import build_report
    rep = build_report(service, str(tmp_path / "no_results"))
    g = rep["guided"]
    assert g["episode_used_guided"] and g["episode_matches_active_checkpoint"] is True
    assert g["encoder"] == "se-2.1-guided" and g["level"]["n"] == 500
    assert rep["evaluation"] is None or rep["evaluation"]["legacy"] is True
    assert {_sha(os.path.join(FT51B, f"expected_sarsa_{r}.npz")) for r in ROBOTS} == set(FT51B_SHA.values())


# --- frontend contract ------------------------------------------------------------------
def test_frontend_api_contract():
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    res = client.get("/api/v1/results")
    assert res.status_code == 200
    g = res.json()["guided_rl"]
    for key in ("status", "errors", "checkpoint", "manifest", "training_history", "evaluation",
                "evaluation_binding", "verification", "verification_binding", "training_mode"):
        assert key in g, key
    assert g["training_mode"]["ui_can_train"] is False
    meta = g["checkpoint"]["meta"]
    for key in ("checkpoint_id", "encoder", "training_episodes", "training_seed", "alpha", "gamma",
                "q_table_size_by_robot", "sha256_by_robot"):
        assert key in meta, key
    assert meta["sha256_by_robot"] == FT51B_SHA
    for level in ("easy", "medium", "hard"):
        lv = g["evaluation"]["levels"][level]
        for key in ("n", "team_count", "robot_1_count", "robot_2_count", "team", "robot_1", "robot_2",
                    "team_ci95", "advice_agreement"):
            assert key in lv, key
    sim = client.get("/api/v1/simulation").json()
    agents = client.get("/api/v1/agents").json()["agents"]
    guided = next(a for a in agents if a["id"] == GUIDED_AGENT_ID)
    assert guided["encoder"] == "se-2.1-guided" and guided["variants"]["2"]["available"] is True
    assert guided["online_learning_supported"] is True
    assert "loaded_policy" in sim["session"]
    bad = client.post("/api/v1/simulation/configure", json={"num_robots": 1, "agent": GUIDED_AGENT_ID})
    if not guided["variants"]["1"]["available"]:
        assert bad.status_code == 409 and bad.json()["detail"]["code"] == "VARIANT_UNAVAILABLE"
        assert "solo" in bad.json()["detail"]["message"]
