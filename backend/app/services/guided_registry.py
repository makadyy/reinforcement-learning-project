"""Strict loader for the active se-2.1-guided Expected SARSA policy pair.

The active pair is named by ``experiments/omnistock_rl/active_checkpoint.json``.
Every path in that manifest is resolved relative to ``experiments/omnistock_rl``
and must stay inside it. Both robot tables are verified (SHA-256, encoder
contract, layout, task allocation, robot id, matching training metadata) before
anything is loaded; on any failure the policy is reported unavailable with a
precise reason and nothing is partially loaded.
"""
from __future__ import annotations

import hashlib
import json
import os

from app.algorithms.agents import RobotPolicySet
from app.environment import guided_encoder as ge
from app.environment.env import ACTIONS
from app.environment.layout import LAYOUT_ID
from app.environment.task_allocation import TASK_ALLOCATION_ID

GUIDED_AGENT_ID = "expected_sarsa_guided"
ROBOT_IDS = ("robot_1", "robot_2")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXPERIMENTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "omnistock_rl")
MANIFEST_NAME = "active_checkpoint.json"

# The ft51b pair was trained before paired metadata (policy_pair_id /
# independent_policy) existed. It is accepted without those fields only when both
# table hashes equal these verified values; any other pair must carry them.
LEGACY_UNPAIRED_PAIRS = {
    "ft51b": {"robot_1": "7ea550f29ba9bb3e4d965efa52bea4a0897593ba456b9d9852ba2b74e8ee0665",
              "robot_2": "73b344b398ff9a17d3769d1279ea7ae8a5dda641808c7f02962d75efc1eaee25"},
}
PAIR_FIELDS = ("training_seed", "training_episodes", "alpha", "gamma", "layout_id", "task_allocation",
               "encoder", "encoder_version", "algorithm", "state_radices", "state_feature_order")


class GuidedCheckpointError(Exception):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_inside(base, relative):
    """Resolve a manifest path relative to ``base``; reject absolute paths and traversal."""
    if not isinstance(relative, str) or not relative or os.path.isabs(relative) or ":" in relative:
        raise GuidedCheckpointError(f"Manifest path must be relative to experiments/omnistock_rl: {relative!r}")
    base_real = os.path.realpath(base)
    target = os.path.realpath(os.path.normpath(os.path.join(base_real, relative)))
    if os.path.commonpath([base_real, target]) != base_real:
        raise GuidedCheckpointError(f"Manifest path escapes experiments/omnistock_rl: {relative!r}")
    return target


def file_stamp(path):
    """Cache key for one file: size + nanosecond mtime (None when absent)."""
    try:
        st = os.stat(path)
    except OSError:
        return (path, None, None)
    return (path, st.st_size, st.st_mtime_ns)


def _read_json(path, what):
    try:
        with open(path, "r", encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise GuidedCheckpointError(f"{what} not found: {os.path.relpath(path, PROJECT_ROOT)}") from None
    except (OSError, ValueError) as exc:
        raise GuidedCheckpointError(f"{what} is unreadable: {exc}") from None


def guided_policy_class():
    # Imported lazily: training module pulls in the environment stack.
    from app.training.guided_rl import GuidedExpectedSARSA
    return GuidedExpectedSARSA


IDENTITY_FIELDS = ("algorithm", "encoder", "layout_id", "task_allocation", "training_seed", "training_episodes",
                   "alpha", "gamma", "policy_pair_id", "theoretical_state_space")


TABULAR_ALGORITHMS = ("q_learning", "sarsa", "expected_sarsa")


def _robot_tables(ckpt_dir):
    """{robot_id: npz} for ``<algorithm>_<robot>.npz`` tables: robot_1 required, robot_2 optional (solo)."""
    if not os.path.isdir(ckpt_dir):
        raise GuidedCheckpointError(f"Checkpoint directory missing: {ckpt_dir}")
    names = os.listdir(ckpt_dir)
    tables = {}
    for rid in ROBOT_IDS:
        hits = [n for n in names if n.endswith(f"_{rid}.npz") and n[:-len(f"_{rid}.npz")] in TABULAR_ALGORITHMS]
        if len(hits) > 1:
            raise GuidedCheckpointError(f"More than one {rid} Q-table in {ckpt_dir}")
        if hits:
            tables[rid] = os.path.join(ckpt_dir, hits[0])
    if "robot_1" not in tables:
        raise GuidedCheckpointError(f"robot_1 Q-table missing in {ckpt_dir}")
    return tables


def checkpoint_identity(ckpt_dir):
    """Identity of a guided checkpoint pair: SHA-256 of both model files + key metadata.

    Written into every evaluation report and required again at promotion time, so a
    report can only ever vouch for the exact two Q-table files it evaluated.
    """
    identity = {"sha256_by_robot": {}, "metadata_by_robot": {}}
    for rid, npz in _robot_tables(ckpt_dir).items():
        meta = _read_json(os.path.splitext(npz)[0] + ".json", f"{rid} checkpoint metadata")
        identity["sha256_by_robot"][rid] = _sha256(npz)
        identity["metadata_by_robot"][rid] = {k: meta.get(k) for k in IDENTITY_FIELDS}
    return identity


def verify_report_binding(report, ckpt_dir):
    """Raise unless ``report`` was produced from exactly the model files in ``ckpt_dir``."""
    bound = report.get("checkpoint_identity") if isinstance(report, dict) else None
    if not isinstance(bound, dict) or not isinstance(bound.get("sha256_by_robot"), dict):
        raise GuidedCheckpointError("Evaluation report has no checkpoint_identity / SHA-256 binding")
    actual = checkpoint_identity(ckpt_dir)
    if set(bound["sha256_by_robot"]) - set(actual["sha256_by_robot"]):
        raise GuidedCheckpointError("Evaluation report covers robots the candidate checkpoint does not have")
    for rid in actual["sha256_by_robot"]:
        reported = bound["sha256_by_robot"].get(rid)
        if not reported:
            raise GuidedCheckpointError(f"Evaluation report is missing the {rid} SHA-256")
        if reported != actual["sha256_by_robot"][rid]:
            raise GuidedCheckpointError(f"Evaluation report belongs to a different checkpoint ({rid} SHA-256 differs)")
        if (bound.get("metadata_by_robot") or {}).get(rid) != actual["metadata_by_robot"][rid]:
            raise GuidedCheckpointError(f"Evaluation report metadata for {rid} differs from the candidate checkpoint")
    return actual


class GuidedRegistry:
    def __init__(self, experiments_dir=EXPERIMENTS_DIR):
        self.experiments_dir = experiments_dir
        self._cache = None          # (stamp, policy_set, meta)

    # ------------------------------------------------------------ manifest
    def manifest_path(self):
        return os.path.join(self.experiments_dir, MANIFEST_NAME)

    def manifest(self):
        manifest = _read_json(self.manifest_path(), "Active checkpoint manifest")
        if manifest.get("schema_version") != 1 or not manifest.get("checkpoint_id"):
            raise GuidedCheckpointError("Active checkpoint manifest has an unsupported schema or no checkpoint_id")
        return manifest

    def checkpoint_dir(self, manifest):
        return resolve_inside(self.experiments_dir, manifest.get("checkpoint_path"))

    def robot_paths(self, manifest):
        directory = self.checkpoint_dir(manifest)
        return {rid: os.path.join(directory, f"expected_sarsa_{rid}.npz") for rid in ROBOT_IDS}

    # ------------------------------------------------------------ validation
    def _validate_robot(self, rid, path, manifest):
        meta_path = os.path.splitext(path)[0] + ".json"
        if not os.path.isfile(path):
            raise GuidedCheckpointError(f"{rid} Q-table missing: {os.path.basename(path)}")
        meta = _read_json(meta_path, f"{rid} checkpoint metadata")
        expected = {
            "schema_version": 4, "algorithm": "expected_sarsa",
            "encoder": ge.GUIDED_ENCODER_VERSION, "encoder_version": ge.GUIDED_ENCODER_VERSION,
            "state_radices": list(ge.GUIDED_RADICES), "state_feature_order": list(ge.GUIDED_FEATURE_ORDER),
            "theoretical_state_space": ge.GUIDED_STATE_SPACE,
            "action_space_version": "warehouse-actions-v1", "actions": list(ACTIONS),
            "layout_id": LAYOUT_ID, "task_allocation": TASK_ALLOCATION_ID, "robot_id": rid,
        }
        for key, value in expected.items():
            if meta.get(key) != value:
                raise GuidedCheckpointError(f"{rid} metadata mismatch on '{key}': expected {value!r}, got {meta.get(key)!r}")
        if not meta.get("sha256") or meta.get("checkpoint_sha256") != meta.get("sha256"):
            raise GuidedCheckpointError(f"{rid} metadata has missing or inconsistent SHA-256 fields")
        actual = _sha256(path)
        if actual != meta["sha256"]:
            raise GuidedCheckpointError(f"{rid} Q-table SHA-256 does not match its metadata (file changed or corrupted)")
        pinned = (manifest.get("sha256_by_robot") or {}).get(rid)
        if pinned is not None and pinned != actual:
            raise GuidedCheckpointError(f"{rid} Q-table SHA-256 does not match the active manifest")
        for key in ("encoder", "algorithm", "layout_id", "task_allocation", "training_seed", "training_episodes"):
            if key in manifest and manifest[key] != meta.get(key):
                raise GuidedCheckpointError(f"{rid} metadata '{key}' disagrees with the active manifest")
        return meta

    def _validate_pair(self, metas, manifest):
        first, second = metas["robot_1"], metas["robot_2"]
        for key in PAIR_FIELDS:
            if first.get(key) != second.get(key):
                raise GuidedCheckpointError(f"Robot policy pair disagrees on '{key}'")
        pair_ids = [m.get("policy_pair_id") for m in metas.values()]
        independent = [m.get("independent_policy") for m in metas.values()]
        legacy = LEGACY_UNPAIRED_PAIRS.get(manifest.get("checkpoint_id"))
        if any(p is not None for p in pair_ids) or any(i is not None for i in independent):
            if not all(pair_ids) or pair_ids[0] != pair_ids[1]:
                raise GuidedCheckpointError("Robot policies do not share one policy_pair_id")
            if not all(i is True for i in independent):
                raise GuidedCheckpointError("Robot policies are not marked independent_policy: true")
            return pair_ids[0]
        if legacy and all(metas[rid]["sha256"] == legacy[rid] for rid in ROBOT_IDS):
            return None  # verified pre-pairing artifact
        raise GuidedCheckpointError("Checkpoint pair lacks policy_pair_id / independent_policy metadata")

    def _stamp(self):
        files = [self.manifest_path()]
        try:
            manifest = self.manifest()
            for path in self.robot_paths(manifest).values():
                files += [path, os.path.splitext(path)[0] + ".json"]
        except GuidedCheckpointError:
            pass
        return tuple(file_stamp(f) for f in files)

    def load(self):
        """Return (policy_set, meta) or raise GuidedCheckpointError with a precise reason."""
        stamp = self._stamp()
        if self._cache is not None and self._cache[0] == stamp:
            return self._cache[1], self._cache[2]
        manifest = self.manifest()
        paths = self.robot_paths(manifest)
        metas = {rid: self._validate_robot(rid, path, manifest) for rid, path in paths.items()}
        pair_id = self._validate_pair(metas, manifest)
        cls = guided_policy_class()
        policies = {}
        for rid, path in paths.items():
            policy = cls()
            policy.load(path)
            policy.epsilon = 0.0
            policies[rid] = policy
        first = metas["robot_1"]
        meta = {
            "checkpoint_id": manifest["checkpoint_id"], "policy_pair_id": pair_id,
            "algorithm": first["algorithm"], "encoder": first["encoder"],
            "layout_id": first["layout_id"], "task_allocation": first["task_allocation"],
            "training_seed": first.get("training_seed"), "training_episodes": first.get("training_episodes"),
            "episodes": first.get("training_episodes"),
            "alpha": first.get("alpha"), "gamma": first.get("gamma"),
            "theoretical_state_space": first["theoretical_state_space"],
            "q_table_size_by_robot": {rid: int(m.get("q_table_size", 0)) for rid, m in metas.items()},
            "q_table_size": sum(int(m.get("q_table_size", 0)) for m in metas.values()),
            "sha256_by_robot": {rid: m["sha256"] for rid, m in metas.items()},
            "sha256": first["sha256"],
            "legacy_unpaired_metadata": pair_id is None,
            "independent_policy": True,
        }
        self._cache = (stamp, RobotPolicySet(policies), meta)
        return self._cache[1], meta

    def status(self):
        try:
            _, meta = self.load()
            return {"available": True, "reason": None, "meta": meta}
        except GuidedCheckpointError as exc:
            self._cache = None
            return {"available": False, "reason": str(exc), "meta": None}
        except Exception as exc:  # corrupted npz etc.
            self._cache = None
            return {"available": False, "reason": f"Checkpoint could not be loaded: {type(exc).__name__}: {exc}",
                    "meta": None}

    def _binding(self, report, manifest):
        """How an evaluation report is tied to the active checkpoint files."""
        if report.get("checkpoint_identity") is None:
            pinned = manifest.get("sha256_by_robot") or {}
            # Reports written before hash binding existed: accepted only for the
            # hash-pinned legacy pair whose files the manifest pins.
            if LEGACY_UNPAIRED_PAIRS.get(manifest.get("checkpoint_id")) == pinned:
                return {"status": "pre_binding_report",
                        "note": "Report predates SHA-256 binding; the checkpoint files are pinned by the manifest."}
            raise GuidedCheckpointError("Evaluation report has no checkpoint_identity / SHA-256 binding")
        verify_report_binding(report, self.checkpoint_dir(manifest))
        return {"status": "sha256_verified", "note": "Report SHA-256 values match both active model files."}

    def artifacts(self):
        """Manifest summary, training history and evaluation reports; explicit errors, never raises."""
        out = {"status": "unavailable", "checkpoint": self.status(), "manifest": None,
               "training_history": None, "evaluation": None, "evaluation_binding": None,
               "verification": None, "verification_binding": None,
               "training_mode": {"ui_can_train": False,
                                 "how": "CLI only: python -m app.training.guided_rl train ... ; "
                                        "promotion: python -m app.services.guided_registry RUN_DIR DEV_REPORT"},
               "errors": []}
        try:
            manifest = self.manifest()
            out["manifest"] = manifest
        except GuidedCheckpointError as exc:
            out["errors"].append(str(exc))
            return out
        try:
            out["training_history"] = _read_json(resolve_inside(self.experiments_dir, manifest.get("training_history_path")),
                                                 "Training history")
        except GuidedCheckpointError as exc:
            out["errors"].append(str(exc))
        for key, field, what in (("evaluation", "evaluation_report_path", "Evaluation report"),
                                 ("verification", "verification_report_path", "Verification report")):
            if key == "verification" and not manifest.get(field):
                continue
            try:
                report = _read_json(resolve_inside(self.experiments_dir, manifest.get(field)), what)
                out[f"{key}_binding"] = self._binding(report, manifest)
                out[key] = report
            except GuidedCheckpointError as exc:
                # Never show numbers that cannot be tied to the active model files.
                out["errors"].append(f"{what}: {exc}")
                out[f"{key}_binding"] = {"status": "rejected", "note": str(exc)}
        out["status"] = "ok" if out["checkpoint"]["available"] and not out["errors"] else "partial"
        return out


def activate_checkpoint(run_dir, dev_report_path, experiments_dir=EXPERIMENTS_DIR,
                        min_dev_seed=960000, min_episodes=200):
    """Explicitly promote a trained run to the active checkpoint (atomic manifest swap).

    Rules (all must hold, otherwise GuidedCheckpointError and the manifest is untouched):
      * ``run_dir`` lies under experiments/omnistock_rl/checkpoints and passes the full
        pair validation used by the live registry;
      * the development report covers easy/medium/hard with >= ``min_episodes`` each on
        development seeds only: [960000, 990000). Final holdout seeds (990000+) can
        never be used for model selection;
      * the report's checkpoint_identity SHA-256 values equal the candidate's two model
        files and its recorded metadata equals the candidate's metadata.
    """
    base = os.path.realpath(experiments_dir)
    run_real = os.path.realpath(run_dir)
    checkpoints = os.path.join(base, "checkpoints")
    if os.path.commonpath([checkpoints, run_real]) != checkpoints:
        raise GuidedCheckpointError("Run directory must be inside experiments/omnistock_rl/checkpoints")
    report = _read_json(dev_report_path, "Development evaluation report")
    start, n = report.get("seed_start"), report.get("episodes_per_level")
    if not isinstance(start, int) or not isinstance(n, int) or start < min_dev_seed or start + n > 990000:
        raise GuidedCheckpointError("Promotion needs a development-seed report within [960000, 990000); "
                                    "final holdout seeds (990000+) cannot be used for model selection")
    levels = report.get("levels") or {}
    if set(levels) != {"easy", "medium", "hard"} or any(int(v.get("n", 0)) < min_episodes for v in levels.values()):
        raise GuidedCheckpointError(f"Development report must cover easy/medium/hard with >= {min_episodes} episodes each")
    identity = verify_report_binding(report, run_real)
    report_real = os.path.realpath(dev_report_path)
    if os.path.commonpath([base, report_real]) != base:
        raise GuidedCheckpointError("Development report must be stored inside experiments/omnistock_rl")
    run_id = os.path.basename(run_real)
    rel = os.path.relpath(run_real, base).replace(os.sep, "/")
    meta1 = identity["metadata_by_robot"]["robot_1"]
    candidate = {
        "schema_version": 1, "checkpoint_id": run_id, "checkpoint_path": rel,
        "training_history_path": f"{rel}/training_history.json",
        "evaluation_report_path": os.path.relpath(report_real, base).replace(os.sep, "/"),
        "evaluation_kind": "development",
        "algorithm": meta1.get("algorithm"), "encoder": meta1.get("encoder"),
        "layout_id": meta1.get("layout_id"), "task_allocation": meta1.get("task_allocation"),
        "training_seed": meta1.get("training_seed"), "training_episodes": meta1.get("training_episodes"),
        "sha256_by_robot": dict(identity["sha256_by_robot"]),
    }
    # Validate against a temporary manifest before swapping.
    tmp = os.path.join(base, f".{MANIFEST_NAME}.candidate")
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(candidate, stream, indent=2)
    probe = GuidedRegistry(experiments_dir)
    probe.manifest_path = lambda: tmp
    try:
        probe.load()
    except Exception:
        os.remove(tmp)
        raise
    os.replace(tmp, os.path.join(base, MANIFEST_NAME))
    return candidate


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Explicitly promote a guided checkpoint run.")
    ap.add_argument("run_dir")
    ap.add_argument("dev_report")
    a = ap.parse_args(argv)
    print(json.dumps(activate_checkpoint(a.run_dir, a.dev_report), indent=2))


if __name__ == "__main__":
    main()
