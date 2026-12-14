"""The held-out evaluation sets and the freeze of L1-v5."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import paths
from ..l1 import robots, rules

FREEZE = Path(__file__).parents[1] / "l1" / "freeze.json"
FILES = {"AA": "heldout_aa_100.json", "AB": "heldout_ab_200.json", "AC": "heldout_ac_200.json"}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(team: str) -> list[dict]:
    """The episodes of a set. AB and AC: every AA scene twice, once for each robot as coordinator."""
    data = json.loads((paths.DATA / FILES[team]).read_text())
    rows = data["episodes"]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if digest != data["episodes_sha256"] or [r["ordinal"] for r in rows] != list(range(len(rows))):
        raise SystemExit(f"{FILES[team]} has changed")
    return rows


def card_text_sha256() -> str:
    teams = [{"agent_0": a, "agent_1": b} for a, b in ("AA", "AB", "BA", "AC", "CA")]
    return hashlib.sha256(json.dumps([robots.HEADER, [robots.team_cards(t) for t in teams]]).encode()).hexdigest()


def current() -> dict:
    here = Path(__file__).parents[1]
    files = ["l1/rules.py", "l1/kinematics.py", "l1/skills.py", "l1/robots.py", "l1/robot_facts.json", "compat/robots.py", "compat/robot_models.py"]
    return dict(rules=rules.RULES["version"], rules_hash=rules.RULES_HASH, sets={t: sha256(paths.DATA / f) for t, f in FILES.items()},
                card_text_sha256=card_text_sha256(), code_sha256={f: sha256(here / f) for f in files},
                robotalk_files_sha256={f: sha256(paths.ROBOTALK_ROOT / f) for f in (
                    "robotalk/evaluation/live_sim_eval.py", "robocasa/utils/sim_tool_executor.py", "robocasa/utils/trajectory_runner.py",
                    "configs/experiments.yaml")})


def check_freeze() -> str:
    """Stops when the rules, the sets, the cards, the L1 code or RoboTalk's simulator files are not the frozen ones."""
    want, now = json.loads(FREEZE.read_text()), current()
    if now != want:
        raise SystemExit("L1-v5 differs from its freeze in: " + ", ".join(k for k in want if want[k] != now.get(k)))
    return now["rules_hash"]


if __name__ == "__main__":
    print("L1-v5 rules", check_freeze())
