# Single-Fan UAV Control Simulation — Portfolio Overview

## Project summary

A deterministic Python-based 2D simulation and analysis environment for a single-fan / ducted-fan UAV controlled through thrust-vectoring vanes, with an optional moving-mass pitch-assist mechanism.

The project was built to answer a practical engineering question:

> How much attitude and position-control authority can a compact single-fan vehicle obtain from vane-based thrust vectoring, and when does an auxiliary moving mass provide meaningful benefit?

This repository is a simulation and design-analysis project. It does not claim to be a calibrated predictor of real-flight performance.

## Engineering scope

- 2D rigid-body translational and pitch dynamics
- fan-thrust, vane-force, drag, gravity, and angular-damping models
- motor lag, servo lag, vane limits, and servo-rate limits
- ArduPilot-inspired cascaded position, attitude, rate, and actuator-control structure
- DIRECT, RATE, STABILIZE-like, ALT_HOLD-like, and LOITER-like modes
- deterministic disturbance, command, and regression scenarios
- vane-authority, saturation, and controller-gain analysis
- optional moving-mass pitch-assist model with position, velocity, and acceleration constraints
- interactive simulation, replay, plots, reports, and reproducible analysis artifacts
- four-vane mixer interfaces and ArduPilot SingleCopter mapping documentation

## Key design principles

### 1. Deterministic validation before learning-based control

The simulator emphasizes repeatable scenarios, hard acceptance gates, regression tests, and interpretable controller behavior before adding reinforcement learning. This makes it possible to distinguish modeling or control improvements from random training variation.

### 2. Physical actuator constraints are part of the analysis

The project tracks more than final position error. It also evaluates vane saturation, authority limits, servo-rate limiting, moving-mass rail contact, velocity and acceleration limiting, oscillation, overshoot, and settling behavior.

### 3. Baselines are compared fairly

Vane-only and moving-mass-assisted variants can be tuned and evaluated independently under the same scenario definitions and acceptance criteria. The moving-mass variant is treated as an auxiliary actuator rather than assumed to be beneficial by design.

### 4. Simulation claims are kept separate from flight claims

Results are presented as relative design and controller comparisons within the modeled environment. Hardware, HIL, Pixhawk, and real-flight validation are separate future stages.

## Representative work

- developed a 2D single-fan rigid-body plant and interactive simulator
- structured an ArduPilot-inspired cascaded control architecture
- implemented LOITER-like command and disturbance scenarios
- analyzed vane authority, actuator saturation, and limiting behavior
- modeled and evaluated constrained moving-mass pitch assistance
- built deterministic controller-search and regression workflows
- generated synchronized videos, plots, workbooks, CSV summaries, and verification manifests
- documented sign conventions, mixer mapping, experiment scope, and limitations

## Personal role and authorship transparency

The repository owner defined the research direction, system requirements, physical assumptions, comparison questions, validation criteria, and integration decisions, and reviewed the resulting behavior and artifacts. Coding agents were used extensively during implementation and iteration.

Accordingly, this project should be presented as an **engineering-directed, agent-assisted development project**, not as a claim that every line was manually authored without assistance. The value of the work lies in problem formulation, model and controller decisions, validation design, review, debugging, and integration into a coherent research tool.

## Technology

- Python
- NumPy
- pygame
- matplotlib
- deterministic unit and regression testing
- JSON parameter profiles
- CSV, Markdown, spreadsheet, image, GIF, and video analysis outputs
- Git and pull-request-based development

## Current limitations

- two-dimensional dynamics only
- pitch-axis equivalent vane model rather than complete 3D four-vane aerodynamics
- no roll, yaw, or swirl model
- no experimentally identified aerodynamic coefficients
- no direct firmware-in-the-loop equivalence with ArduPilot
- no hardware or real-flight safety validation

## Next research steps

1. identify model parameters from bench and flight data
2. extend to 3D roll, pitch, and yaw dynamics
3. connect four independent vane actuators and allocation logic
4. compare the standalone model with ArduPilot SITL/HIL behavior
5. evaluate reinforcement-learning policies against deterministic controller baselines
6. validate selected designs progressively through bench tests and controlled flight experiments

## Repository navigation

- [Main README](README.md) — installation, controls, model details, analysis workflow, and documentation map
- [`docs/`](docs/) — technical notes, mappings, experiment definitions, and limitations
- [`analysis/`](analysis/) — deterministic evaluation and optimization workflows
- [`tests/`](tests/) — unit and regression coverage
- [`params/`](params/) and [`profiles/`](profiles/) — reproducible configurations
- [`results/`](results/) — selected committed analysis and media artifacts
