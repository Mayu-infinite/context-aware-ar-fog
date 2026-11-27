using System;
using System.Collections.Generic;

namespace Cafog.Core
{
    public enum CuePhase { Idle, Arming, Active, Releasing }

    public enum HazardKind { Turn, Narrow, Initiation }

    public readonly struct Footstep
    {
        public readonly Float2 Position;
        /// <summary>Walking direction at the step (unit vector on the ground plane).</summary>
        public readonly Float2 Forward;
        /// <summary>-1 left foot, +1 right foot.</summary>
        public readonly int Side;
        public readonly int Index;

        public Footstep(Float2 position, Float2 forward, int side, int index)
        {
            Position = position;
            Forward = forward;
            Side = side;
            Index = index;
        }
    }

    public sealed class Hazard
    {
        public HazardKind Kind;
        public double DistanceM;
        public double Risk;
        public double TurnDeg;
        public double WidthM;
    }

    public sealed class CueOutput
    {
        public CuePhase Phase;
        public List<Footstep> Footsteps = new List<Footstep>();
        /// <summary>Metronome tempo, or 0 when the auditory cue is off.</summary>
        public double MetronomeBpm;
        public Hazard Hazard;
        public string Reason = "";

        public bool Active => Phase == CuePhase.Active || Phase == CuePhase.Releasing;
    }

    /// <summary>
    /// Turns a risk profile into a stable, minimal cue: immediate adaptive footsteps along
    /// the predicted route through turns and narrow passages, plus an optional metronome.
    /// </summary>
    public sealed class CueController
    {
        readonly CueConfig _cfg;
        readonly PatientProfile _profile;
        public CuePhase Phase { get; private set; } = CuePhase.Idle;
        List<Footstep> _footsteps = new List<Footstep>();
        double? _since;
        double _activatedAt;
        double? _deviatingSince;
        Hazard _hazard;

        public CueController(CueConfig cfg, PatientProfile profile)
        {
            _cfg = cfg;
            _profile = profile;
        }

        /// <summary>Backward-compatible entry point used by the parity tool and older call sites.</summary>
        public static List<Footstep> PlanFootsteps(
            PredictedPath path, double endS, PatientProfile profile, CueConfig cfg, int firstSide = -1)
            => AdaptiveFootstepPlanner.Plan(path, endS, profile, cfg, firstSide: firstSide);

        Hazard Detect(RiskProfile risk, PredictedPath path, double speed)
        {
            bool stationary = speed < _cfg.stationarySpeedMps;
            double reach = stationary ? _cfg.initiationDistanceM : _cfg.triggerDistanceM;
            int k = risk.FirstAbove(_cfg.onRisk, reach);
            if (k < 0) return null;
            double s = risk.ArcM[k];
            double end = s + _cfg.extendPastHazardM;

            double maxRisk = 0, maxTurnRatio = 0, maxNarrowRatio = 0;
            for (int i = 0; i < risk.ArcM.Length; i++)
            {
                if (risk.ArcM[i] < s || risk.ArcM[i] > end) continue;
                maxRisk = Math.Max(maxRisk, risk.Risk[i]);
                maxTurnRatio = Math.Max(maxTurnRatio, risk.TurnRatio[i]);
                maxNarrowRatio = Math.Max(maxNarrowRatio, risk.NarrowRatio[i]);
            }
            double turnDeg = 0, width = double.PositiveInfinity;
            for (int i = 0; i < path.Count; i++)
            {
                if (path.ArcM[i] < s - 0.5 || path.ArcM[i] > end) continue;
                turnDeg = Math.Max(turnDeg, path.TurnDeg[i]);
                width = Math.Min(width, path.WidthM[i]);
            }
            // Combined risk already fired; record whichever demand dominates in the region.
            var kind = maxTurnRatio >= maxNarrowRatio ? HazardKind.Turn : HazardKind.Narrow;
            if (stationary) kind = HazardKind.Initiation;
            return new Hazard { Kind = kind, DistanceM = s, Risk = maxRisk, TurnDeg = turnDeg, WidthM = width };
        }

        public CueOutput Update(RiskProfile risk, PredictedPath path, Float2 user, double speedMps, double t)
        {
            if (risk == null || path == null) return Release(t, "no traversable route ahead", force: true);

            Hazard hazard = Detect(risk, path, speedMps);
            double level = risk.MaxWithin(_cfg.triggerDistanceM + _cfg.extendPastHazardM);

            if (Phase == CuePhase.Idle || Phase == CuePhase.Arming)
            {
                if (hazard == null)
                {
                    Phase = CuePhase.Idle;
                    _since = null;
                    return new CueOutput { Phase = Phase, Reason = "spatial demand within tolerance" };
                }
                if (Phase == CuePhase.Idle)
                {
                    Phase = CuePhase.Arming;
                    _since = t;
                }
                if (t - _since.Value >= _cfg.onHoldS) Activate(path, hazard, t);
                return Output($"{hazard.Kind} risk {hazard.Risk:F2}");
            }

            _hazard = hazard ?? _hazard;
            MaybeReplanOrExtend(path, user, t);

            if (level <= _cfg.offRisk && t - _activatedAt >= _cfg.minActiveS)
            {
                if (Phase != CuePhase.Releasing)
                {
                    Phase = CuePhase.Releasing;
                    _since = t;
                }
                else if (t - _since.Value >= _cfg.offHoldS) return Release(t, "demand resolved");
            }
            else if (Phase == CuePhase.Releasing) Phase = CuePhase.Active;

            if (_footsteps.Count == 0) _footsteps = Plan(path);
            return Output("guiding through high-demand space");
        }

        void Activate(PredictedPath path, Hazard hazard, double t)
        {
            Phase = CuePhase.Active;
            _activatedAt = t;
            _hazard = hazard;
            _deviatingSince = null;
            _footsteps = Plan(path);
        }

        List<Footstep> Plan(PredictedPath path)
            => AdaptiveFootstepPlanner.Plan(path, HazardEnd(), _profile, _cfg);

        double HazardEnd()
            => (_hazard?.DistanceM ?? 0.0) + _cfg.extendPastHazardM;

        void MaybeReplanOrExtend(PredictedPath path, Float2 user, double t)
        {
            double deviation = AdaptiveFootstepPlanner.MeanDeviation(_footsteps, path);
            bool force = false;
            if (deviation > _cfg.replanDeviationM)
            {
                if (!_deviatingSince.HasValue) _deviatingSince = t;
                else if (t - _deviatingSince.Value >= _cfg.replanHoldS) force = true;
            }
            else _deviatingSince = null;

            _footsteps = AdaptiveFootstepPlanner.Refresh(
                _footsteps, path, user, HazardEnd(), _profile, _cfg, force);
            if (force) _deviatingSince = null;
        }

        CueOutput Release(double t, string reason, bool force = false)
        {
            if (force && Phase == CuePhase.Active && t - _activatedAt < _cfg.minActiveS)
                return Output("holding cue: route temporarily lost");
            Phase = CuePhase.Idle;
            _footsteps = new List<Footstep>();
            _since = null;
            _hazard = null;
            _deviatingSince = null;
            return new CueOutput { Phase = Phase, Reason = reason };
        }

        CueOutput Output(string reason)
        {
            bool active = Phase == CuePhase.Active || Phase == CuePhase.Releasing;
            var output = new CueOutput { Phase = Phase, Reason = reason };
            if (active && _cfg.audioEnabled) output.MetronomeBpm = 60.0 / GenModel.StepTimeS(_profile.cueSpeedMps, _profile);
            if (active && _cfg.visualEnabled) output.Footsteps = new List<Footstep>(_footsteps);
            if (active) output.Hazard = _hazard;
            return output;
        }
    }
}
