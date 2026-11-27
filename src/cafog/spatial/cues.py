from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from cafog.spatial.config import CueConfig, PatientProfile
from cafog.spatial.gen import RiskProfile, step_half_width, step_time_s
from cafog.spatial.geometry import right_of
from cafog.spatial.path import PredictedPath


class CuePhase(StrEnum):
    IDLE = "IDLE"
    ARMING = "ARMING"
    ACTIVE = "ACTIVE"
    RELEASING = "RELEASING"


class HazardKind(StrEnum):
    TURN = "TURN"
    NARROW = "NARROW"
    INITIATION = "INITIATION"


@dataclass(frozen=True)
class Footstep:
    position: np.ndarray
    yaw_rad: float
    side: int
    index: int


@dataclass
class Hazard:
    kind: HazardKind
    distance_m: float
    risk: float
    turn_deg: float
    width_m: float


@dataclass
class CueOutput:
    phase: CuePhase
    footsteps: list[Footstep] = field(default_factory=list)
    metronome_bpm: float | None = None
    hazard: Hazard | None = None
    reason: str = ""

    @property
    def active(self) -> bool:
        return self.phase in (CuePhase.ACTIVE, CuePhase.RELEASING)


def plan_footsteps(
    path: PredictedPath,
    end_s: float,
    profile: PatientProfile,
    cfg: CueConfig,
    first_side: int = -1,
    *,
    start_s: float | None = None,
    start_index: int = 0,
    max_count: int | None = None,
) -> list[Footstep]:
    """Immediate adaptive footsteps along the predicted route (port of AdaptiveFootstepPlanner).

    Samples the path at the patient's step length, orients each foot to the local tangent
    (so they rotate through a turn), clamps the left/right offset inside observed passage
    width, and stops before unknown or insufficiently clear floor.
    """
    stride = profile.cue_step_length_m
    if stride <= 0 or path.arc_m.size < 2:
        return []
    end_s = min(end_s, path.length_m)
    s = cfg.first_step_offset_m if start_s is None else float(start_s)
    remaining = cfg.max_footsteps if max_count is None else max_count
    steps: list[Footstep] = []
    side = first_side
    for i in range(remaining):
        if s > end_s + 1e-9:
            break
        k = int(np.clip(np.searchsorted(path.arc_m, s), 0, len(path.arc_m) - 1))
        if not path.known_free[k] or path.clearance_m[k] < cfg.footstep_min_clearance_m:
            break
        tangent = path.tangent_at(s)
        ahead = path.tangent_at(s + stride)
        dpsi = np.arctan2(tangent[0] * ahead[1] - tangent[1] * ahead[0], float(tangent @ ahead))
        half_width = float(step_half_width(dpsi, profile))
        room = (
            min(float(path.clearance_m[k]), 0.5 * float(path.width_m[k]))
            - cfg.footstep_min_clearance_m
        )
        if room < 0:
            break
        half_width = min(half_width, room)
        pos = path.point_at(s) + side * half_width * right_of(tangent)
        steps.append(
            Footstep(
                position=pos,
                yaw_rad=float(np.arctan2(tangent[1], tangent[0])),
                side=side,
                index=start_index + i,
            )
        )
        side = -side
        s += stride
    return steps


def arc_of(path: PredictedPath, position: np.ndarray) -> float:
    d = np.linalg.norm(path.points - np.asarray(position, dtype=float), axis=1)
    return float(path.arc_m[int(np.argmin(d))])


def footsteps_deviation(steps: list[Footstep], path: PredictedPath) -> float:
    if not steps:
        return np.inf
    pts = np.array([s.position for s in steps])
    d = np.linalg.norm(pts[:, None, :] - path.points[None, :, :], axis=-1).min(axis=1)
    return float(np.mean(d))


def prune_passed(
    steps: list[Footstep], user_xz: np.ndarray, pass_margin_m: float = 0.1
) -> list[Footstep]:
    kept: list[Footstep] = []
    for step in steps:
        heading = np.array([np.cos(step.yaw_rad), np.sin(step.yaw_rad)])
        if float((step.position - user_xz) @ heading) > pass_margin_m:
            kept.append(step)
    return kept


def refresh_footsteps(
    current: list[Footstep],
    path: PredictedPath,
    user_xz: np.ndarray,
    end_s: float,
    profile: PatientProfile,
    cfg: CueConfig,
    force_replan: bool,
) -> list[Footstep]:
    """Prune passed targets, keep world-anchored ones, top up farther along the route."""
    steps = prune_passed(list(current), user_xz)
    if force_replan or not steps:
        return plan_footsteps(path, end_s, profile, cfg)
    # Soft drift: keep world-anchored targets until CueController's replan hold elapses.
    if footsteps_deviation(steps, path) > cfg.replan_deviation_m:
        return steps

    last = steps[-1]
    need = cfg.max_footsteps - len(steps)
    if need <= 0:
        return steps
    more = plan_footsteps(
        path,
        end_s,
        profile,
        cfg,
        first_side=-last.side,
        start_s=arc_of(path, last.position) + profile.cue_step_length_m,
        start_index=last.index + 1,
        max_count=need,
    )
    return steps + more


class CueController:
    """Turns a risk profile into a stable, minimal cue (adaptive footsteps + metronome)."""

    def __init__(self, cfg: CueConfig, profile: PatientProfile):
        self.cfg = cfg
        self.profile = profile
        self.phase = CuePhase.IDLE
        self.footsteps: list[Footstep] = []
        self._since: float | None = None
        self._activated_at = 0.0
        self._deviating_since: float | None = None
        self._hazard: Hazard | None = None

    def reset(self) -> None:
        self.__init__(self.cfg, self.profile)

    def _detect(self, risk: RiskProfile, path: PredictedPath, speed: float) -> Hazard | None:
        cfg = self.cfg
        stationary = speed < cfg.stationary_speed_mps
        reach = cfg.initiation_distance_m if stationary else cfg.trigger_distance_m
        k = risk.first_above(cfg.on_risk, reach)
        if k is None:
            return None
        s = float(risk.arc_m[k])
        region = (risk.arc_m >= s) & (risk.arc_m <= s + cfg.extend_past_hazard_m)
        kind = (
            HazardKind.TURN
            if risk.turn_ratio[region].max() >= risk.narrow_ratio[region].max()
            else HazardKind.NARROW
        )
        if stationary:
            kind = HazardKind.INITIATION
        on_path = (path.arc_m >= s - 0.5) & (path.arc_m <= s + cfg.extend_past_hazard_m)
        return Hazard(
            kind,
            s,
            float(risk.risk[region].max()),
            float(path.turn_deg[on_path].max()),
            float(path.width_m[on_path].min()),
        )

    def update(
        self,
        risk: RiskProfile | None,
        path: PredictedPath | None,
        user_xz: np.ndarray,
        speed_mps: float,
        t: float,
    ) -> CueOutput:
        cfg = self.cfg
        if risk is None or path is None:
            return self._release(t, "no traversable route ahead", force=True)

        hazard = self._detect(risk, path, speed_mps)
        reach = cfg.trigger_distance_m + cfg.extend_past_hazard_m
        level = risk.max_within(reach)

        if self.phase in (CuePhase.IDLE, CuePhase.ARMING):
            if hazard is None:
                self.phase, self._since = CuePhase.IDLE, None
                return CueOutput(self.phase, reason="spatial demand within tolerance")
            if self.phase == CuePhase.IDLE:
                self.phase, self._since = CuePhase.ARMING, t
            if t - self._since >= cfg.on_hold_s:
                self._activate(path, hazard, t)
            return self._output(f"{hazard.kind.value} risk {hazard.risk:.2f}")

        self._hazard = hazard or self._hazard
        self._maybe_replan_or_extend(path, user_xz, t)

        if level <= cfg.off_risk and t - self._activated_at >= cfg.min_active_s:
            if self.phase != CuePhase.RELEASING:
                self.phase, self._since = CuePhase.RELEASING, t
            elif t - self._since >= cfg.off_hold_s:
                return self._release(t, "demand resolved")
        elif self.phase == CuePhase.RELEASING:
            self.phase = CuePhase.ACTIVE

        if not self.footsteps:
            self.footsteps = self._plan(path)
        return self._output("guiding through high-demand space")

    def _activate(self, path: PredictedPath, hazard: Hazard, t: float) -> None:
        self.phase = CuePhase.ACTIVE
        self._activated_at = t
        self._hazard = hazard
        self._deviating_since = None
        self.footsteps = self._plan(path)

    def _plan(self, path: PredictedPath) -> list[Footstep]:
        return plan_footsteps(path, self._hazard_end(), self.profile, self.cfg)

    def _hazard_end(self) -> float:
        return (self._hazard.distance_m if self._hazard else 0.0) + self.cfg.extend_past_hazard_m

    def _maybe_replan_or_extend(self, path: PredictedPath, user_xz: np.ndarray, t: float) -> None:
        deviation = footsteps_deviation(self.footsteps, path)
        force = False
        if deviation > self.cfg.replan_deviation_m:
            if self._deviating_since is None:
                self._deviating_since = t
            elif t - self._deviating_since >= self.cfg.replan_hold_s:
                force = True
        else:
            self._deviating_since = None

        self.footsteps = refresh_footsteps(
            self.footsteps, path, user_xz, self._hazard_end(), self.profile, self.cfg, force
        )
        if force:
            self._deviating_since = None

    def _release(self, t: float, reason: str, force: bool = False) -> CueOutput:
        if (
            force
            and self.phase == CuePhase.ACTIVE
            and t - self._activated_at < self.cfg.min_active_s
        ):
            return self._output("holding cue: route temporarily lost")
        self.phase = CuePhase.IDLE
        self.footsteps = []
        self._since = None
        self._hazard = None
        self._deviating_since = None
        return CueOutput(self.phase, reason=reason)

    def _output(self, reason: str) -> CueOutput:
        active = self.phase in (CuePhase.ACTIVE, CuePhase.RELEASING)
        bpm = None
        if active and self.cfg.audio_enabled:
            bpm = 60.0 / step_time_s(self.profile.cue_speed_mps, self.profile)
        return CueOutput(
            phase=self.phase,
            footsteps=list(self.footsteps) if active and self.cfg.visual_enabled else [],
            metronome_bpm=bpm,
            hazard=self._hazard if active else None,
            reason=reason,
        )
