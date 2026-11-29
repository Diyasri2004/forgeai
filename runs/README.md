# runs/

This folder holds the **committed evidence** that the factory works: one sub-folder per full run
(requirements, groundability audit, agent definitions v0 and final, generated eval set + generation log,
per-iteration scorecards, change log, judge self-test, usage and `REPORT.md`).

It is filled by `scripts/run_demos.ps1` (or `.sh`) using a REAL model. Do not hand-edit anything in here,
and never commit output produced with `FORGE_BACKEND=mock` (that backend is only for offline plumbing tests).
