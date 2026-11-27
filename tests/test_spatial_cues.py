import numpy as np
from spatial_helpers import straight_path

from cafog.spatial.config import CueConfig, ValueConfig, make_profile
from cafog.spatial.cues import CueController, CuePhase, plan_footsteps, refresh_footsteps
from cafog.spatial.gen import assess_path


def run(controller, path, times, user_z=0.0, speed=0.8):
    risk = assess_path(path, make_profile("pd_fog"), ValueConfig())
    out = None
    for t in times:
        out = controller.update(risk, path, np.array([0.0, user_z]), speed, t)
    return out


def test_footsteps_alternate_and_follow_path():
    path = straight_path()
    steps = plan_footsteps(path, 3.0, make_profile("pd_fog"), CueConfig())
    assert len(steps) >= 4
    sides = [s.side for s in steps]
    assert all(a == -b for a, b in zip(sides, sides[1:], strict=False))
    gaps = np.diff([s.position[1] for s in steps])
    assert np.allclose(gaps, make_profile("pd_fog").cue_step_length_m, atol=1e-6)
    assert all(abs(s.position[0]) > 0.05 for s in steps)
    assert abs(steps[0].position[1] - CueConfig().first_step_offset_m) < 1e-6


def test_footsteps_stop_at_unknown_floor():
    path = straight_path()
    path.known_free[path.arc_m > 1.2] = False
    steps = plan_footsteps(path, 4.0, make_profile("pd_fog"), CueConfig())
    assert steps and max(s.position[1] for s in steps) <= 1.2


def test_footsteps_stay_inside_narrow_passage():
    path = straight_path(width=0.7)
    cfg = CueConfig(footstep_min_clearance_m=0.15)
    steps = plan_footsteps(path, 3.0, make_profile("pd_fog"), cfg)
    assert steps
    # Half-width of 0.7 m passage minus clearance leaves at most ~0.2 m lateral room.
    assert all(abs(s.position[0]) <= 0.21 for s in steps)


def test_refresh_prunes_passed_and_tops_up_ahead():
    path = straight_path()
    profile = make_profile("pd_fog")
    cfg = CueConfig(max_footsteps=5)
    initial = plan_footsteps(path, 4.0, profile, cfg)
    assert len(initial) == 5
    first_pos = initial[0].position.copy()
    # Walk past the first two targets; keep the rest world-anchored and append ahead.
    refreshed = refresh_footsteps(
        initial, path, np.array([0.0, 1.4]), 4.0, profile, cfg, force_replan=False
    )
    assert all(s.position[1] > 1.4 for s in refreshed)
    assert len(refreshed) == 5
    assert not np.allclose(refreshed[0].position, first_pos)
    # Gait phase continues alternating from the kept steps.
    sides = [s.side for s in refreshed]
    assert all(a == -b for a, b in zip(sides, sides[1:], strict=False))


def test_cue_requires_sustained_risk_then_activates():
    ctrl = CueController(CueConfig(on_hold_s=0.2), make_profile("pd_fog"))
    path = straight_path(turn_deg_at=(2.0, 90))
    assert run(ctrl, path, [0.0]).phase == CuePhase.ARMING
    out = run(ctrl, path, [0.1, 0.25])
    assert out.phase == CuePhase.ACTIVE
    assert out.footsteps and out.metronome_bpm and out.hazard is not None


def test_no_cue_on_clear_straight_path():
    ctrl = CueController(CueConfig(), make_profile("pd_fog"))
    out = run(ctrl, straight_path(), np.arange(0, 3, 0.1))
    assert out.phase == CuePhase.IDLE and not out.footsteps


def test_cue_releases_after_hold_once_demand_resolves():
    cfg = CueConfig(on_hold_s=0.0, min_active_s=0.5, off_hold_s=0.5)
    ctrl = CueController(cfg, make_profile("pd_fog"))
    run(ctrl, straight_path(turn_deg_at=(2.0, 90)), [0.0, 0.1])
    assert ctrl.phase == CuePhase.ACTIVE
    out = run(ctrl, straight_path(), [1.0, 1.2])
    assert out.phase == CuePhase.RELEASING
    out = run(ctrl, straight_path(), [1.6, 1.8])
    assert out.phase == CuePhase.IDLE


def test_audio_and_visual_can_be_disabled_per_patient():
    ctrl = CueController(CueConfig(on_hold_s=0.0, audio_enabled=False), make_profile("pd_fog"))
    out = run(ctrl, straight_path(turn_deg_at=(2.0, 90)), [0.0, 0.1])
    assert out.active and out.metronome_bpm is None and out.footsteps


def test_active_cue_extends_footsteps_as_user_advances():
    cfg = CueConfig(on_hold_s=0.0, max_footsteps=6)
    ctrl = CueController(cfg, make_profile("pd_fog"))
    path = straight_path(turn_deg_at=(2.5, 90))
    out = run(ctrl, path, [0.0, 0.1])
    assert out.phase == CuePhase.ACTIVE
    first_z = out.footsteps[0].position[1]
    out = run(ctrl, path, [0.5, 1.0], user_z=1.2)
    assert out.footsteps and out.footsteps[0].position[1] > first_z
    # Trail stays populated ahead of the user (capped by hazard end, not only max_footsteps).
    assert len(out.footsteps) >= 4
    assert all(s.position[1] > 1.2 for s in out.footsteps)
