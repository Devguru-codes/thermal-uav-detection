"""The serving alert rule must equal the research one; the tracker must keep IDs on smooth motion."""

from __future__ import annotations

import importlib.util
import random

import pytest

from app.config import BACKEND_DIR
from app.inference.types import Detection
from app.tracking.alerts import AlertRule
from app.tracking.tracker import Track, Tracker

RESEARCH = BACKEND_DIR.parent / "research" / "eval" / "track_alerts.py"


def research_alerts():
    spec = importlib.util.spec_from_file_location("track_alerts", RESEARCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.alerts


def random_frames(seed: int, n_frames: int = 600, n_ids: int = 25):
    rng = random.Random(seed)
    frames = []
    for _ in range(n_frames):
        ids = rng.sample(range(n_ids), rng.randint(0, 8))
        frames.append({"tracks": [[i, round(rng.random(), 3), 1.0, 2.0, 3.0, 4.0] for i in ids]})
    return frames


@pytest.mark.parametrize("seed, n, m, t", [(0, 5, 10, 0.4), (1, 1, 2, 0.4), (2, 3, 5, 0.6), (3, 8, 10, 0.3),
                                           (4, 10, 30, 0.5), (5, 1, 1, 0.9)])
def test_alert_rule_equals_research(seed, n, m, t):
    frames = random_frames(seed)
    expected = research_alerts()(frames, n, m, t)
    rule = AlertRule(n, m, t, classes={0})
    for f, fr in enumerate(frames):
        hits = rule.update([Track(i, 0, s, tuple(box)) for i, s, *box in fr["tracks"]])
        assert [(h.track.score, list(h.track.box), h.new) for h in hits] == expected[f], f"frame {f}"


def random_walk_frames(seed: int, n_frames: int = 1500):
    """People that walk, vanish and come back under a new track id (an ID switch), plus newcomers."""
    rng = random.Random(seed)
    people = {k: [rng.uniform(0, 600), rng.uniform(0, 400)] for k in range(12)}
    tid, frames = {k: k for k in people}, []
    next_id = 100
    for _ in range(n_frames):
        tracks = []
        for k, (x, y) in people.items():
            people[k] = [x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)]
            if rng.random() < 0.01:  # tracker loses this person and later gives a new id
                tid[k], next_id = next_id, next_id + 1
            if rng.random() < 0.85:
                tracks.append([tid[k], round(rng.random(), 3), x, y, x + 12, y + 30])
        frames.append({"tracks": tracks})
    return frames


@pytest.mark.parametrize("seed, merge_frames, merge_dist", [(0, 30, 2.0), (1, 10, 1.0), (2, 90, 3.0), (3, 0, 0.0)])
def test_alert_merge_equals_research(seed, merge_frames, merge_dist):
    frames = random_walk_frames(seed)
    expected = research_alerts()(frames, 3, 6, 0.4, merge_frames, merge_dist)
    rule = AlertRule(3, 6, 0.4, classes={0}, merge_frames=merge_frames, merge_dist=merge_dist)
    for f, fr in enumerate(frames):
        hits = rule.update([Track(i, 0, s, tuple(box)) for i, s, *box in fr["tracks"]])
        assert [(h.track.score, list(h.track.box), h.new) for h in hits] == expected[f], f"frame {f}"
    if merge_frames:  # merging must actually have removed some alerts on this data
        plain = research_alerts()(frames, 3, 6, 0.4)
        assert sum(new for c in expected for *_, new in c) < sum(new for c in plain for *_, new in c)


def test_alert_rule_classes_reconfigure_and_errors():
    rule = AlertRule(2, 3, 0.5, classes={0})
    car, person = Track(7, 1, 0.9, (0, 0, 1, 1)), Track(1, 0, 0.9, (0, 0, 1, 1))
    assert rule.update([car, person]) == []
    hits = rule.update([car, person])
    assert [(h.track.track_id, h.new) for h in hits] == [(1, True)]  # cars never alert
    assert [(h.track.track_id, h.new) for h in rule.update([person])] == [(1, False)]
    rule.reconfigure(1, 1, 0.95)
    assert rule.update([Track(2, 0, 0.9, (0, 0, 1, 1))]) == []  # new threshold applies
    with pytest.raises(ValueError):
        rule.reconfigure(3, 2, 0.5)


def test_alert_rule_memory_is_bounded():
    rule = AlertRule(5, 10, 0.4, classes={0})
    for f in range(5000):
        rule.update([Track(f, 0, 0.1, (0, 0, 1, 1))])  # a new low-score id every frame: never confirmed
    assert len(rule._hits) < 300 and not rule.confirmed


def test_tracker_keeps_one_id_on_a_moving_box():
    tr = Tracker()
    ids = set()
    for k in range(60):
        x = 100 + 3 * k
        out = tr.update([Detection(0, 0.9, (x, 100, x + 12, 130)), Detection(1, 0.8, (400, 300, 460, 330))], (512, 640))
        ids |= {t.track_id for t in out if t.class_id == 0}
        if k > 2:
            assert len(out) == 2
    assert len(ids) == 1


def test_tracker_low_scores_do_not_start_tracks():
    tr = Tracker()
    assert all(tr.update([Detection(0, 0.15, (10, 10, 20, 30))], (512, 640)) == [] for _ in range(10))
