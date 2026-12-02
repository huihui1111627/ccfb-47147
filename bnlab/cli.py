"""Command-line entry point: ``python run.py <command>``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_verify(_args) -> int:
    from bnlab.data import generate_dataset
    from bnlab.verify import run_verification

    data = generate_dataset()
    rep = run_verification(data, write=True)
    for c in rep["checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    print("ALL PASSED" if rep["all_passed"] else "SOME CHECKS FAILED")
    return 0 if rep["all_passed"] else 1


def cmd_experiments(args) -> int:
    from bnlab.experiments import run_experiments
    run_experiments(quick=args.quick)
    return 0


def cmd_all(args) -> int:
    from bnlab.data import generate_dataset
    from bnlab.experiments import run_experiments
    from bnlab.verify import run_verification

    data = generate_dataset()
    report = run_verification(data, write=True)
    for c in report["checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    if not report["all_passed"] and not args.keep_going:
        print("Verification failed; aborting experiments (use --keep-going to run anyway).")
        return 1
    run_experiments(quick=args.quick, verify_report=report)
    return 0


def cmd_serve(args) -> int:
    from bnlab.webapp import serve
    serve(host=args.host, port=args.port)
    return 0


def cmd_rebuild(_args) -> int:
    from bnlab.experiments import rebuild_outputs
    rebuild_outputs()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BN statistics behaviour simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_v = sub.add_parser("verify", help="run numerical-equivalence checks")
    p_v.set_defaults(func=cmd_verify)

    p_e = sub.add_parser("experiments", help="run the experiment grid and build web/data.js")
    p_e.add_argument("--quick", action="store_true", help="small smoke-test grid")
    p_e.set_defaults(func=cmd_experiments)

    p_a = sub.add_parser("all", help="verify + experiments")
    p_a.add_argument("--quick", action="store_true")
    p_a.add_argument("--keep-going", action="store_true")
    p_a.set_defaults(func=cmd_all)

    p_s = sub.add_parser("serve", help="serve the dashboard on localhost")
    p_s.add_argument("--host", default="127.0.0.1")
    p_s.add_argument("--port", type=int, default=8791)
    p_s.set_defaults(func=cmd_serve)

    p_r = sub.add_parser("rebuild", help="regenerate web/data.js + summary.md from artifacts/results.json")
    p_r.set_defaults(func=cmd_rebuild)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
