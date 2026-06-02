# Methodology

## Problem framing

Each sample uses a fixed-length history from one tropical storm to predict the
next displacement:

```text
(delta latitude, delta longitude)
```

The predicted displacement is added to the latest observed position. This
formulation provides a meaningful persistence baseline: predict no movement.

## Input features

Each timestep contains:

- latitude and longitude;
- wind speed in knots;
- pressure and a pressure-availability flag;
- latitude and wrapped-longitude displacement;
- travelled distance in kilometres;
- sine and cosine of the initial bearing;
- elapsed hours since the previous observation.

Pressure value `0` is treated as missing because it is not a valid atmospheric
pressure measurement. Missing numeric values are imputed from the training
set only. Standardization statistics are also fitted on the training set only.

Storms with more than one coordinate at the same timestamp are excluded from
modelling. The source table contains a small number of ambiguous trajectories
near the antimeridian. Excluding the complete storm avoids silently selecting
one conflicting point or mixing two positions at one timestep.

## Data split

Storms are ordered by their first timestamp and assigned chronologically:

- first 70%: training;
- next 15%: validation;
- final 15%: test.

No storm appears in more than one partition. No window crosses a storm
boundary. This makes evaluation stricter than a row-level random split and
prevents near-duplicate timesteps from leaking into multiple partitions.

## Metrics

Reports include:

- mean geographic error in kilometres;
- median geographic error in kilometres;
- 90th-percentile geographic error in kilometres;
- root mean squared geographic error in kilometres;
- mean absolute latitude and longitude error in degrees.

The persistence baseline must be evaluated before interpreting LSTM results.

## Reproducibility

The CLI records configuration, split sizes, baseline metrics, LSTM metrics,
and training history in `artifacts/lstm/report.json`. Model artifacts are
excluded from Git because they are generated outputs.
