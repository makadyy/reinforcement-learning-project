"""Central policy registry: every policy the UI offers, per robot count, with proof.

A *policy* (stable id, e.g. ``sarsa``) has *variants* per robot count (1 = solo,
2 = paired). A variant is only ``available`` when its versioned manifest under
``experiments/omnistock_rl/variants/`` names a checkpoint whose files, metadata
and manifest SHA-256 values all agree and whose encoder/robot count match.
Evaluation numbers are exposed only when the report's checkpoint_identity is
bound to those exact files.

Families
  compact   Q-Learning / SARSA / Expected SARSA on se-2.1-guided(-solo)
  guided    Guided Expected SARSA: paired = ft51b via active_checkpoint.json
            (GuidedRegistry, unchanged); solo = its own versioned variant
  ensemble  Q-averaging / majority vote over the three compact members of the
            same robot count; a composite manifest pins every member SHA-256
  hrl       Hierarchical Options/SMDP manager-worker (app.hrl)

Legacy se-1.3 paired checkpoints in backend/data/checkpoints are still honoured
for the three tabular ids when no compact variant manifest exists (2 robots only).

CLI (from backend/):
  python -m app.services.model_registry status
  python -m app.services.model_registry promote --policy sarsa --robots 1 --ckpt DIR --dev-report R --gate-report G [--final-report F]
  python -m app.services.model_registry ensemble-manifest --robots 2 [--dev-report R --final-report F]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from app.environment import guided_encoder as ge
from app.services.guided_registry import (EXPERIMENTS_DIR, GUIDED_AGENT_ID, GuidedCheckpointError, GuidedRegistry,
                                          _read_json, checkpoint_identity, file_stamp, resolve_inside,
                                          verify_report_binding)

HRL_ID = "hierarchical_smdp"
TABULAR = ("q_learning", "sarsa", "expected_sarsa")
POLICY_SPECS = {
    "q_learning": {"label": "Q-Learning", "family": "compact", "algorithm": "q_learning"},
    "sarsa": {"label": "SARSA", "family": "compact", "algorithm": "sarsa"},
    "expected_sarsa": {"label": "Expected SARSA", "family": "compact", "algorithm": "expected_sarsa"},
    "ensemble": {"label": "Ensemble (Q-Averaging)", "family": "ensemble", "strategy": "q_average"},
    "ensemble_vote": {"label": "Ensemble (Majority Vote)", "family": "ensemble", "strategy": "majority_vote"},
    GUIDED_AGENT_ID: {"label": "Guided Expected SARSA (se-2.1)", "family": "guided", "algorithm": "expected_sarsa"},
    HRL_ID: {"label": "Hierarchical RL (Options/SMDP)", "family": "hrl"},
}
ROBOT_COUNTS = (1, 2)
VARIANT_SCHEMA = 1
SPLIT_RANGES = {"development": (960000, 970000), "promotion_gate": (970000, 980000),
                "final_holdout_v2": (991000, 992000), "final_holdout_ft51b": (990000, 990500)}


class VariantUnavailable(LookupError):
    """Raised with a precise, user-facing reason when a (policy, robot count) cannot run."""


def variant_name(policy_id, num_robots):
    return f"{policy_id}__{'solo' if int(num_robots) == 1 else 'paired'}"


def _require(cond, message):
    if not cond:
        raise GuidedCheckpointError(message)


def _q_fingerprint(policy_set):
    """SHA-256 over the live Q-tables (child weights), stable across processes."""
    h = hashlib.sha256()
    members = []
    for rid in sorted(getattr(policy_set, "policies", {})):
        p = policy_set.policies[rid]
        members.extend([(rid, m) for m in getattr(p, "members", [p])])
    for rid, m in members:
        h.update(rid.encode())
        for k in sorted(getattr(m, "Q", {})):
            h.update(int(k).to_bytes(8, "little", signed=False) + np.asarray(m.Q[k], np.float32).tobytes())
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, experiments_dir=EXPERIMENTS_DIR, guided=None, legacy=None):
        self.experiments_dir = experiments_dir
        self.variants_dir = os.path.join(experiments_dir, "variants")
        self.guided = guided or GuidedRegistry(experiments_dir)
        self.legacy = legacy                      # optional legacy se-1.3 PolicyRegistry
        self._cache = {}

    # ------------------------------------------------------------------ manifests
    def manifest_path(self, policy_id, num_robots):
        return os.path.join(self.variants_dir, variant_name(policy_id, num_robots) + ".json")

    def _manifest(self, policy_id, num_robots):
        path = self.manifest_path(policy_id, num_robots)
        if not os.path.isfile(path):
            return None
        m = _read_json(path, f"{variant_name(policy_id, num_robots)} manifest")
        _require(isinstance(m, dict), "Variant manifest must be a JSON object")
        _require(m.get("schema_version") == VARIANT_SCHEMA, "Unsupported variant manifest schema")
        _require(m.get("policy_id") == policy_id and m.get("num_robots") == int(num_robots),
                 "Variant manifest policy/robot count does not match its file name")
        return m

    def _stamp(self, paths):
        return tuple(file_stamp(p) for p in paths)

    # ------------------------------------------------------------------ validation
    def _validate_compact(self, policy_id, n, m, family):
        from app.training.compact_rl import load_policy_set
        for key in ("checkpoint_id", "checkpoint_path", "encoder", "algorithm", "sha256_by_robot"):
            _require(key in m, f"Variant manifest missing '{key}'")
        _require(isinstance(m["sha256_by_robot"], dict), "sha256_by_robot must be an object")
        ckpt = resolve_inside(self.experiments_dir, m["checkpoint_path"])
        expected_enc = ge.encoder_for(n)
        _require(m["encoder"] == expected_enc, f"Variant encoder {m['encoder']} != {expected_enc} for {n} robot(s)")
        _require(m["algorithm"] == POLICY_SPECS[policy_id]["algorithm"], "Variant algorithm mismatch")
        try:
            policies, info = load_policy_set(ckpt)
        except (OSError, ValueError) as exc:
            raise GuidedCheckpointError(f"Checkpoint failed validation: {exc}") from exc
        _require(info["num_robots"] == n, f"Checkpoint has {info['num_robots']} robot table(s), variant needs {n}")
        _require(info["encoder"] == expected_enc and info["algorithm"] == m["algorithm"], "Checkpoint encoder/algorithm mismatch")
        actual = {rid: meta["sha256"] for rid, meta in info["metas"].items()}
        _require(actual == m["sha256_by_robot"], "Manifest SHA-256 does not match the checkpoint files")
        meta = {"policy_id": policy_id, "family": family, "num_robots": n, "checkpoint_id": m["checkpoint_id"],
                "checkpoint_path": m["checkpoint_path"], "algorithm": m["algorithm"], "encoder": m["encoder"],
                "sha256_by_robot": actual, "policy_pair_id": info["metas"]["robot_1"].get("policy_pair_id"),
                "training_seed": info["metas"]["robot_1"].get("training_seed"),
                "training_episodes": info["metas"]["robot_1"].get("training_episodes"),
                "alpha": info["metas"]["robot_1"].get("alpha"), "gamma": info["metas"]["robot_1"].get("gamma"),
                "q_table_size_by_robot": {rid: int(x.get("q_table_size", 0)) for rid, x in info["metas"].items()},
                "observation": "compact"}
        return policies, meta

    def _validate_ensemble(self, policy_id, n, m):
        from app.training.compact_rl import make_ensemble
        _require(isinstance(m.get("members"), dict) and set(m["members"]) == set(TABULAR),
                 "Ensemble manifest must pin q_learning, sarsa and expected_sarsa members")
        member_sets, member_meta = [], {}
        for mid in TABULAR:
            policy, meta = self.load(mid, n)
            pinned = m["members"][mid]
            _require(isinstance(pinned, dict) and pinned.get("sha256_by_robot") == meta.get("sha256_by_robot"),
                     f"Ensemble member {mid} SHA-256 differs from the pinned composite manifest")
            member_sets.append(policy)
            member_meta[mid] = {k: meta.get(k) for k in ("checkpoint_id", "sha256_by_robot", "encoder")}
        policies = make_ensemble(member_sets, POLICY_SPECS[policy_id]["strategy"])
        meta = {"policy_id": policy_id, "family": "ensemble", "num_robots": n,
                "checkpoint_id": f"{policy_id}:{'+'.join(member_meta[x]['checkpoint_id'] for x in TABULAR)}",
                "strategy": POLICY_SPECS[policy_id]["strategy"], "encoder": ge.encoder_for(n),
                "members": member_meta, "observation": "compact",
                "sha256_by_robot": {rid: hashlib.sha256("".join(member_meta[x]["sha256_by_robot"][rid]
                                                                for x in TABULAR).encode()).hexdigest()
                                    for rid in member_sets[0].policies}}
        return policies, meta

    def _validate_hrl(self, policy_id, n, m):
        try:
            from app.hrl import HierarchicalPolicySet
        except ImportError as exc:
            raise GuidedCheckpointError(f"Hierarchical RL module unavailable: {exc}") from exc
        for key in ("checkpoint_id", "checkpoint_path", "sha256_by_artifact"):
            _require(key in m, f"Variant manifest missing '{key}'")
        ckpt = resolve_inside(self.experiments_dir, m["checkpoint_path"])
        try:
            policy = HierarchicalPolicySet.load(ckpt)
            ident = HierarchicalPolicySet.checkpoint_identity(ckpt)
        except (OSError, ValueError) as exc:
            raise GuidedCheckpointError(f"Hierarchical checkpoint failed validation: {exc}") from exc
        _require(ident.get("sha256_by_artifact") == m["sha256_by_artifact"], "Manifest SHA-256 does not match HRL artifacts")
        _require(len(policy.robot_ids) == n, f"HRL checkpoint has {len(policy.robot_ids)} robot(s), variant needs {n}")
        meta = {"policy_id": policy_id, "family": "hrl", "num_robots": n, "checkpoint_id": m["checkpoint_id"],
                "checkpoint_path": m["checkpoint_path"], "encoder": policy.encoder,
                "options_version": policy.options_version, "sha256_by_artifact": ident["sha256_by_artifact"],
                "sha256_by_robot": {rid: ident["sha256_by_artifact"] and hashlib.sha256(
                    json.dumps(ident["sha256_by_artifact"], sort_keys=True).encode()).hexdigest()
                    for rid in policy.robot_ids},
                "algorithm": policy.algorithm, "observation": "hrl"}
        return policy, meta

    # ------------------------------------------------------------------ public API
    def load(self, policy_id, num_robots):
        """(policy object, identity meta) for a validated variant; VariantUnavailable otherwise."""
        n = int(num_robots)
        if policy_id not in POLICY_SPECS:
            raise VariantUnavailable(f"Unknown policy '{policy_id}'")
        spec = POLICY_SPECS[policy_id]
        if spec["family"] == "guided" and n == 2:
            status = self.guided.status()
            if not status["available"]:
                raise VariantUnavailable(status["reason"])
            policy, meta = self.guided.load()
            return policy, {**meta, "policy_id": policy_id, "family": "guided", "num_robots": 2,
                            "observation": "compact", "encoder": ge.GUIDED_ENCODER_VERSION,
                            "certified_baseline": True}
        try:
            m = self._manifest(policy_id, n)
        except GuidedCheckpointError as exc:
            raise VariantUnavailable(str(exc)) from exc
        if m is None:
            legacy = self._legacy(policy_id, n)
            if legacy is not None:
                return legacy
            raise VariantUnavailable(self._missing_reason(policy_id, n))
        key = (policy_id, n)
        try:
            files = self._variant_files(spec["family"], m)
            stamp = self._stamp([self.manifest_path(policy_id, n), *files])
            if key in self._cache and self._cache[key][0] == stamp:
                return self._cache[key][1], self._cache[key][2]
            if spec["family"] in ("compact", "guided"):
                policy, meta = self._validate_compact(policy_id, n, m, spec["family"])
            elif spec["family"] == "ensemble":
                policy, meta = self._validate_ensemble(policy_id, n, m)
            else:
                policy, meta = self._validate_hrl(policy_id, n, m)
        except (GuidedCheckpointError, VariantUnavailable) as exc:
            self._cache.pop(key, None)
            raise VariantUnavailable(str(exc)) from exc
        self._cache[key] = (stamp, policy, meta)
        return policy, meta

    def _variant_files(self, family, m):
        if family == "ensemble":
            return [self.manifest_path(mid, m["num_robots"]) for mid in TABULAR]
        path = m.get("checkpoint_path")
        if not isinstance(path, str):
            return []
        try:
            ckpt = resolve_inside(self.experiments_dir, path)
        except GuidedCheckpointError:
            return []
        if not os.path.isdir(ckpt):
            return [ckpt]
        return [os.path.join(ckpt, f) for f in sorted(os.listdir(ckpt)) if f.endswith((".npz", ".json"))]

    def _legacy(self, policy_id, n):
        if self.legacy is None or policy_id not in TABULAR + ("ensemble", "ensemble_vote") or n != 2:
            return None
        try:
            if not self.legacy.trained(policy_id):
                return None
            policy = self.legacy.get(policy_id)
        except LookupError:
            return None
        meta = self.legacy.meta(policy_id) or {}
        return policy, {**meta, "policy_id": policy_id, "family": "legacy", "num_robots": 2,
                        "observation": "native", "encoder": "se-1.3", "checkpoint_id": f"legacy:{policy_id}"}

    def _missing_reason(self, policy_id, n):
        kind = "solo (1-robot)" if n == 1 else "paired (2-robot)"
        if POLICY_SPECS[policy_id]["family"] == "ensemble":
            return (f"No validated {kind} ensemble manifest: it needs promoted {kind} Q-Learning, SARSA and "
                    f"Expected SARSA variants with the same encoder")
        return (f"No validated {kind} checkpoint is registered for {POLICY_SPECS[policy_id]['label']}; "
                f"train one (Training page or CLI) and promote it")

    def status(self, policy_id, num_robots):
        try:
            _, meta = self.load(policy_id, num_robots)
            return {"available": True, "reason": None, "meta": meta}
        except VariantUnavailable as exc:
            return {"available": False, "reason": str(exc), "meta": None}

    def evaluation(self, policy_id, num_robots):
        """Manifest-linked reports, each exposed only if bound to the variant's exact files."""
        n = int(num_robots)
        if POLICY_SPECS[policy_id]["family"] == "guided" and n == 2:
            art = self.guided.artifacts()
            return {"final": art.get("evaluation"), "final_binding": art.get("evaluation_binding"),
                    "verification": art.get("verification"), "evaluation_kind": (art.get("manifest") or {}).get("evaluation_kind"),
                    "training_history_path": (art.get("manifest") or {}).get("training_history_path")}
        out = {"evaluation_kind": None}
        try:
            m = self._manifest(policy_id, n)
            meta = self.load(policy_id, n)[1]
        except (GuidedCheckpointError, VariantUnavailable) as exc:
            return {"error": str(exc)}
        if m is None:
            return {"error": self._missing_reason(policy_id, n)}
        for key in ("development", "promotion_gate", "final"):
            rel = (m.get("reports") or {}).get(key)
            if not rel:
                continue
            try:
                report = _read_json(resolve_inside(self.experiments_dir, rel), f"{key} report")
                self._check_report(report, policy_id, n, m, key)
                out[key] = report
                out[f"{key}_binding"] = {"status": "sha256_verified", "note": "Report identity matches the variant's files."}
            except GuidedCheckpointError as exc:
                out[f"{key}_binding"] = {"status": "rejected", "note": str(exc)}
        out["evaluation_kind"] = "final_holdout" if out.get("final") else ("promotion_gate" if out.get("promotion_gate") else "development")
        out["checkpoint_id"] = meta.get("checkpoint_id")
        return out

    def _check_report(self, report, policy_id, n, m, key):
        _require(isinstance(report, dict) and isinstance(report.get("levels"), dict), "Report must be an object with levels")
        for lv, row in report["levels"].items():
            _require(lv in ("easy", "medium", "hard") and isinstance(row, dict), f"Unexpected level {lv!r}")
            _require(isinstance(row.get("n"), int) and row["n"] > 0 and 0 <= row.get("team_count", -1) <= row["n"],
                     f"Inconsistent counts for {lv}")
        start, per = report.get("seed_start"), report.get("episodes_per_level")
        _require(isinstance(start, int) and isinstance(per, int), "Report seed range missing")
        split = {"development": "development", "promotion_gate": "promotion_gate", "final": "final_holdout_v2"}[key]
        lo, hi = SPLIT_RANGES[split]
        _require(lo <= start and start + per <= hi, f"{key} report seeds {start}+{per} are outside split {split}")
        family = POLICY_SPECS[policy_id]["family"]
        ident = report.get("checkpoint_identity")
        if family in ("compact", "guided"):
            verify_report_binding(report, resolve_inside(self.experiments_dir, m["checkpoint_path"]))
        elif family == "ensemble":
            _require(isinstance(ident, dict) and ident.get("ensemble_strategy") == POLICY_SPECS[policy_id]["strategy"],
                     "Ensemble report strategy does not match")
            members = [self.load(mid, n)[1] for mid in TABULAR]
            got = [x.get("sha256_by_robot") for x in ident.get("members", [])]
            _require(got == [x["sha256_by_robot"] for x in members], "Ensemble report members differ from the pinned members")
        else:
            from app.hrl import HierarchicalPolicySet
            cur = HierarchicalPolicySet.checkpoint_identity(resolve_inside(self.experiments_dir, m["checkpoint_path"]))
            _require(isinstance(ident, dict) and ident.get("sha256_by_artifact") == cur.get("sha256_by_artifact"),
                     "HRL report artifacts differ from the variant's files")

    def policies_view(self):
        out = []
        for pid, spec in POLICY_SPECS.items():
            variants = {}
            for n in ROBOT_COUNTS:
                st = self.status(pid, n)
                meta = st["meta"] or {}
                variants[str(n)] = {
                    "available": st["available"], "reason": st["reason"],
                    "checkpoint_id": meta.get("checkpoint_id"), "encoder": meta.get("encoder"),
                    "family": meta.get("family", spec["family"]), "sha256_by_robot": meta.get("sha256_by_robot"),
                    "certified_baseline": bool(meta.get("certified_baseline")),
                    "online_learning_supported": st["available"],
                    "adaptive_difficulty_supported": st["available"],
                    "evaluation_status": self._eval_status(pid, n) if st["available"] else "none",
                }
            out.append({"id": pid, "label": spec["label"], "family": spec["family"],
                        "supported_robot_counts": [n for n in ROBOT_COUNTS if variants[str(n)]["available"]],
                        "variants": variants})
        return out

    def _eval_status(self, pid, n):
        ev = self.evaluation(pid, n)
        if ev.get("final") is not None:
            return "final_holdout"
        if ev.get("promotion_gate") is not None:
            return "promotion_gate"
        if ev.get("development") is not None:
            return "development"
        return "not_evaluated"

    # ------------------------------------------------------------------ compatibility shims
    def guided_artifacts(self):
        return self.guided.artifacts()

    def get(self, policy_id, num_robots=2):
        return self.load(policy_id, num_robots)[0]

    def trained(self, policy_id, num_robots=2):
        return self.status(policy_id, num_robots)["available"]

    def meta(self, policy_id, num_robots=2):
        return self.status(policy_id, num_robots)["meta"]

    def unavailable_reason(self, policy_id, num_robots=2):
        return self.status(policy_id, num_robots)["reason"]

    # ------------------------------------------------------------------ promotion
    def promote(self, policy_id, num_robots, ckpt, dev_report, gate_report, final_report=None):
        """Explicit, hash-bound promotion of a compact/guided-solo/HRL candidate into its variant manifest."""
        n = int(num_robots)
        spec = POLICY_SPECS[policy_id]
        _require(spec["family"] in ("compact", "guided", "hrl"), "Ensembles are composed with ensemble-manifest")
        _require(not (spec["family"] == "guided" and n == 2), "The paired guided variant is the certified ft51b baseline")
        base = os.path.realpath(self.experiments_dir)
        ckpt_real = os.path.realpath(ckpt)
        _require(os.path.commonpath([os.path.join(base, "checkpoints"), ckpt_real]) == os.path.join(base, "checkpoints"),
                 "Candidate must live under experiments/omnistock_rl/checkpoints")
        rel = os.path.relpath(ckpt_real, base).replace(os.sep, "/")
        if spec["family"] == "hrl":
            from app.hrl import HierarchicalPolicySet
            ident = HierarchicalPolicySet.checkpoint_identity(ckpt_real)
            candidate = {"sha256_by_artifact": ident["sha256_by_artifact"]}
        else:
            ident = checkpoint_identity(ckpt_real)
            meta1 = ident["metadata_by_robot"]["robot_1"]
            candidate = {"sha256_by_robot": ident["sha256_by_robot"], "algorithm": spec["algorithm"],
                         "encoder": ge.encoder_for(n), "training_seed": meta1.get("training_seed"),
                         "training_episodes": meta1.get("training_episodes")}
        reports = {}
        for key, path in (("development", dev_report), ("promotion_gate", gate_report), ("final", final_report)):
            if path:
                reports[key] = os.path.relpath(os.path.realpath(path), base).replace(os.sep, "/")
        _require("development" in reports and "promotion_gate" in reports, "Promotion needs development and promotion_gate reports")
        manifest = {"schema_version": VARIANT_SCHEMA, "policy_id": policy_id, "num_robots": n,
                    "checkpoint_id": os.path.basename(ckpt_real), "checkpoint_path": rel, "reports": reports,
                    "training_history_path": f"{rel}/training_history.json", **candidate}
        os.makedirs(self.variants_dir, exist_ok=True)
        tmp = self.manifest_path(policy_id, n) + ".candidate"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        probe = ModelRegistry(self.experiments_dir, guided=self.guided)
        probe.manifest_path = lambda p, k, _t=tmp: _t if (p, int(k)) == (policy_id, n) else self.manifest_path(p, k)
        try:
            probe.load(policy_id, n)
            for key in reports:
                report = _read_json(resolve_inside(self.experiments_dir, reports[key]), f"{key} report")
                probe._check_report(report, policy_id, n, manifest, key)
        except Exception:
            os.remove(tmp)
            raise
        os.replace(tmp, self.manifest_path(policy_id, n))
        self._cache.pop((policy_id, n), None)
        return manifest

    def attach_report(self, policy_id, num_robots, key, report_path):
        """Bind one more validated report (e.g. the final holdout) to an existing variant manifest."""
        n = int(num_robots)
        _require(key in ("development", "promotion_gate", "final"), "key must be development, promotion_gate or final")
        _require(not (POLICY_SPECS[policy_id]["family"] == "guided" and n == 2), "ft51b reports are certified and immutable")
        self.load(policy_id, n)                                    # variant must be valid now
        path = self.manifest_path(policy_id, n)
        manifest = _read_json(path, "variant manifest")
        if key == "final":
            _require(not manifest.get("reports", {}).get("final"), "A final holdout report is already bound; it is run once")
        base = os.path.realpath(self.experiments_dir)
        rel = os.path.relpath(os.path.realpath(report_path), base).replace(os.sep, "/")
        self._check_report(_read_json(resolve_inside(self.experiments_dir, rel), f"{key} report"), policy_id, n, manifest, key)
        manifest.setdefault("reports", {})[key] = rel
        tmp = path + ".candidate"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp, path)
        self._cache.pop((policy_id, n), None)
        return manifest

    def write_ensemble_manifests(self, num_robots, reports=None):
        n = int(num_robots)
        members = {mid: {k: v for k, v in self.load(mid, n)[1].items() if k in ("checkpoint_id", "sha256_by_robot")}
                   for mid in TABULAR}
        written = []
        for pid in ("ensemble", "ensemble_vote"):
            manifest = {"schema_version": VARIANT_SCHEMA, "policy_id": pid, "num_robots": n,
                        "strategy": POLICY_SPECS[pid]["strategy"], "members": members,
                        "reports": (reports or {}).get(pid, {})}
            os.makedirs(self.variants_dir, exist_ok=True)
            with open(self.manifest_path(pid, n), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            self._cache.pop((pid, n), None)
            self.load(pid, n)
            written.append(self.manifest_path(pid, n))
        return written


def runtime_fingerprint(policy):
    return _q_fingerprint(policy)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("promote")
    p.add_argument("--policy", required=True, choices=sorted(POLICY_SPECS))
    p.add_argument("--robots", type=int, required=True, choices=[1, 2])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dev-report", required=True)
    p.add_argument("--gate-report", required=True)
    p.add_argument("--final-report")
    r = sub.add_parser("attach-report")
    r.add_argument("--policy", required=True, choices=sorted(POLICY_SPECS))
    r.add_argument("--robots", type=int, required=True, choices=[1, 2])
    r.add_argument("--key", required=True, choices=["development", "promotion_gate", "final"])
    r.add_argument("--report", required=True)
    e = sub.add_parser("ensemble-manifest")
    e.add_argument("--robots", type=int, required=True, choices=[1, 2])
    e.add_argument("--reports", help="JSON {policy_id: {development: path, ...}} relative to experiments dir")
    a = ap.parse_args(argv)
    reg = ModelRegistry()
    if a.cmd == "status":
        for row in reg.policies_view():
            print(row["id"], {n: (v["available"], v["checkpoint_id"], v["evaluation_status"], v["reason"])
                              for n, v in row["variants"].items()})
    elif a.cmd == "promote":
        print(json.dumps(reg.promote(a.policy, a.robots, a.ckpt, a.dev_report, a.gate_report, a.final_report), indent=2))
    elif a.cmd == "attach-report":
        print(json.dumps(reg.attach_report(a.policy, a.robots, a.key, a.report)["reports"], indent=2))
    else:
        print(reg.write_ensemble_manifests(a.robots, json.loads(a.reports) if a.reports else None))


if __name__ == "__main__":
    main()
