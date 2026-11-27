using System;
using System.Collections.Generic;

namespace Cafog.Core
{
    /// <summary>
    /// Places immediate, floor-anchored footsteps along the predicted walkable route.
    /// Footprints stay in world coordinates, are pruned when the user passes them, and are
    /// topped up farther ahead so the sequence keeps guiding through a turn or narrow passage.
    /// </summary>
    public static class AdaptiveFootstepPlanner
    {
        /// <summary>
        /// Sample the route from <paramref name="startS"/> at the patient's step length.
        /// Stops before unknown, obstructed or insufficiently clear floor. Lateral offset is
        /// clamped so feet stay inside the observed passage width (important in doorways).
        /// </summary>
        public static List<Footstep> Plan(
            PredictedPath path,
            double endS,
            PatientProfile profile,
            CueConfig cfg,
            double startS = double.NaN,
            int firstSide = -1,
            int startIndex = 0,
            int maxCount = -1)
        {
            var steps = new List<Footstep>();
            if (path == null || path.Count < 2) return steps;

            double stride = profile.cueStepLengthM;
            if (!(stride > 0)) return steps;
            endS = Math.Min(endS, path.LengthM);
            double s = double.IsNaN(startS) ? cfg.firstStepOffsetM : startS;
            int side = firstSide;
            int remaining = maxCount < 0 ? cfg.maxFootsteps : maxCount;

            for (int i = 0; i < remaining; i++)
            {
                if (s > endS + 1e-9) break;
                int k = Math.Min(Math.Max(PredictedPath.SearchSorted(path.ArcM, s), 0), path.Count - 1);
                if (!path.KnownFree[k] || path.ClearanceM[k] < cfg.footstepMinClearanceM) break;

                Float2 tangent = path.TangentAt(s);
                Float2 ahead = path.TangentAt(s + stride);
                double dpsi = Math.Atan2(tangent.Cross(ahead), tangent.Dot(ahead));
                double halfWidth = GenModel.StepHalfWidth(dpsi, profile);
                // Keep the foot inside observed walkable width / clearance.
                double room = Math.Min(path.ClearanceM[k], 0.5 * path.WidthM[k]) - cfg.footstepMinClearanceM;
                if (room < 0) break;
                halfWidth = Math.Min(halfWidth, room);

                Float2 pos = path.PointAt(s) + tangent.RightOf() * (side * halfWidth);
                steps.Add(new Footstep(pos, tangent, side, startIndex + i));
                side = -side;
                s += stride;
            }
            return steps;
        }

        /// <summary>Nearest arc length on the path to a world-ground point.</summary>
        public static double ArcOf(PredictedPath path, Float2 position)
        {
            double best = double.PositiveInfinity;
            int bestI = 0;
            for (int i = 0; i < path.Count; i++)
            {
                Float2 d = path.Points[i] - position;
                double dist2 = d.X * d.X + d.Z * d.Z;
                if (dist2 < best)
                {
                    best = dist2;
                    bestI = i;
                }
            }
            return path.ArcM[bestI];
        }

        public static double MeanDeviation(List<Footstep> steps, PredictedPath path)
        {
            if (steps == null || steps.Count == 0) return double.PositiveInfinity;
            double sum = 0;
            foreach (var step in steps)
            {
                double best = double.PositiveInfinity;
                foreach (var p in path.Points) best = Math.Min(best, (step.Position - p).Length);
                sum += best;
            }
            return sum / steps.Count;
        }

        /// <summary>
        /// Drop footsteps the user has already passed (projected along each step's forward).
        /// </summary>
        public static void PrunePassed(List<Footstep> steps, Float2 user, double passMarginM = 0.1)
        {
            steps.RemoveAll(step => (step.Position - user).Dot(step.Forward) <= passMarginM);
        }

        /// <summary>
        /// Keep world-anchored footsteps that are still ahead, then append new ones farther
        /// along the current route until <see cref="CueConfig.maxFootsteps"/> or the hazard end.
        /// Full replace when the existing trail has drifted off the route.
        /// </summary>
        public static List<Footstep> Refresh(
            List<Footstep> current,
            PredictedPath path,
            Float2 user,
            double endS,
            PatientProfile profile,
            CueConfig cfg,
            bool forceReplan)
        {
            var steps = current != null ? new List<Footstep>(current) : new List<Footstep>();
            PrunePassed(steps, user);

            if (forceReplan || steps.Count == 0)
                return Plan(path, endS, profile, cfg);
            // Soft drift: keep world-anchored targets until CueController's replan hold elapses.
            if (MeanDeviation(steps, path) > cfg.replanDeviationM)
                return steps;

            double lastArc = ArcOf(path, steps[steps.Count - 1].Position);
            int nextSide = -steps[steps.Count - 1].Side;
            int nextIndex = steps[steps.Count - 1].Index + 1;
            int need = cfg.maxFootsteps - steps.Count;
            if (need <= 0) return steps;

            var more = Plan(
                path,
                endS,
                profile,
                cfg,
                startS: lastArc + profile.cueStepLengthM,
                firstSide: nextSide,
                startIndex: nextIndex,
                maxCount: need);
            steps.AddRange(more);
            return steps;
        }
    }
}
