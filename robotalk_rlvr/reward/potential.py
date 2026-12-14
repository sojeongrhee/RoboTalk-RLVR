"""The potential Psi(x) = 0.25 open(x) + 0.75 Phi(x).

open(x)  opening phases passed / 2.
Phi(x)   mean over the goal conditions that do NOT hold in the start state x_0 (0 when there is none) of
         1                                              if the condition holds in x,
         1/4 access + 1/4 (access and away)             otherwise, for its goal objects:
           access  the object is not inside a closed container,
           away    the object has left its start location.
         A condition "k of n objects" uses min(1, objects meeting the test / k). A condition without objects (machine flag, state of a
         part) is 0 or 1.
Everything is read from the goal conditions and the FSM state; there is no rule for a particular task."""
from __future__ import annotations

from copy import deepcopy

W_OPEN, W_PHI = 0.25, 0.75


def goal_items(spec):
    """[(goal objects, how many of them must meet the condition)] per goal condition."""
    out = []
    for c in spec.goal_conditions:
        kind = c["kind"]
        if kind in ("object_at_location", "object_at_location_one_of"):
            out.append(([c["object_id"]], 1))
        elif kind in ("object_count_at_location", "object_count_at_locations"):
            out.append((list(c["object_ids"]), max(1, int(c["count"]))))
        elif kind in ("machine_flag_true", "fixture_part_state"):
            out.append(([], 1))
        else:
            raise ValueError(f"unknown goal condition {kind!r}")
    return out


def _location(state, obj):
    return (state.objects.get(obj) or {}).get("location")


def _root(state, obj, depth=0):
    """The fixture (or holder) the object finally sits in, through objects that stand on objects."""
    loc = _location(state, obj)
    return _root(state, loc, depth + 1) if isinstance(loc, str) and loc in state.objects and depth < 6 else loc


def _in_closed(state, obj):
    r = _root(state, obj)
    if not isinstance(r, str) or r.startswith("held_by_"):
        return False
    parts = (state.fixtures.get(r) or {}).get("parts") or {}
    return any((p or {}).get("state") == "closed" for p in parts.values())


class Potential:
    def __init__(self, replay):
        self.replay = replay
        x0 = deepcopy(replay.mirror.runtime_state)
        self.items = goal_items(replay.mirror.validator._task_spec)
        bits = replay.goal_bits(x0) if self.items else []
        self.open_goals = [i for i, b in enumerate(bits) if not b]
        self.start = {o: (_location(x0, o), _root(x0, o)) for o in x0.objects}

    def _away(self, state, obj):
        loc, root = self.start.get(obj, (None, None))
        return _location(state, obj) != loc or _root(state, obj) != root

    def _goal(self, state, i, bit):
        if bit:
            return 1.0
        objs, need = self.items[i]
        if not objs:
            return 0.0
        need = min(need, len(objs))
        access = [not _in_closed(state, o) for o in objs]
        both = [a and self._away(state, o) for a, o in zip(access, objs)]
        return 0.25 * min(1.0, sum(access) / need) + 0.25 * min(1.0, sum(both) / need)

    def phi(self, state):
        if not self.open_goals:
            return 0.0
        bits = self.replay.goal_bits(state)
        return sum(self._goal(state, i, bits[i]) for i in self.open_goals) / len(self.open_goals)

    def psi(self, state, phase):
        return W_OPEN * min(int(phase), 2) / 2.0 + W_PHI * float(self.phi(state))
