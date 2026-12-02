#!/usr/bin/env python3
"""Entry point for the BN data-parallel statistics lab.

Examples
--------
  .venv/bin/python run.py verify          # numerical equivalence checks
  .venv/bin/python run.py experiments     # full grid + dashboard data
  .venv/bin/python run.py all            # verify then experiments
  .venv/bin/python run.py serve          # open dashboard at http://127.0.0.1:8791
  .venv/bin/python run.py all --quick    # fast smoke run
"""
from bnlab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
