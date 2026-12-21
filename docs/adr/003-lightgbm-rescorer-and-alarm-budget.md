# ADR 003: A monotone LightGBM re-scorer and an alarm budget with a statistical bound

Status: alarm budget accepted; re-scorer tested and off by default, December 2026

## Context

We have a few thousand candidates with about twenty features each. The operator does
not care about AUC; they care about how many plumes they catch for the false alarms
they can afford to check.

## Decision

- LightGBM gradient boosted trees, deliberately small (100 trees, 7 leaves, at least
  40 candidates per leaf) because there are only a few hundred false candidates, with a monotone
  increasing constraint on the detector confidence. The re-scorer can veto a strong
  detection that sits in the sky, but it can never prefer a weaker detection over a
  stronger one that looks identical otherwise. That keeps it predictable for operators.
- Evaluation holds out a whole region (North America, Europe, South America) at a time,
  because a Colombian deployment is also a new region.
- The alarm threshold is set from a budget the operator states (for example 10 percent
  of frames may carry a false alarm). It is chosen on a calibration half of the cameras
  so that a one sided 90 percent Clopper-Pearson upper bound on the false alarm rate
  stays under the budget, then measured on the other half. With few calibration frames
  the bound is wide and the threshold gets stricter, which is the safe direction.

## Consequences

- LightGBM is a new dependency, but small and with wheels everywhere.
- The bound is per frame on the frames we have. It is not a guarantee per day for a
  real camera, whose frames are correlated in time. The README says so.

## Outcome

Region held out, the re-scorer lost to the detector score alone (smoke frames caught at
5 percent false alarms, all regions: 60.1 versus 69.5 percent). The alarm budget with
local calibration held the 10 percent budget in all three regions, while thresholds copied
from other regions broke it in Europe (11.7 percent) or lost plumes in North America
(76.4 versus 83.9 percent caught). The budget logic is the default; the re-scorer is behind
the `--rescorer` flag.
