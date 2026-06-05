"""
run_pipeline.py  —  Full ML pipeline runner for the Sawa Citi thesis.

Usage:
    python run_pipeline.py                 # run all tracks
    python run_pipeline.py --step preprocess
    python run_pipeline.py --step segment
    python run_pipeline.py --step classify
    python run_pipeline.py --step recommend
    python run_pipeline.py --step evaluate
"""

import argparse
import sys
import time


def run_step(name: str, fn):
    print(f"\n{'='*60}")
    print(f"  STEP: {name.upper()}")
    print(f"{'='*60}")
    t0 = time.time()
    fn()
    elapsed = time.time() - t0
    print(f"\n[runner] {name} completed in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Sawa Citi ML Pipeline")
    parser.add_argument(
        "--step",
        choices=["preprocess", "segment", "classify", "recommend", "evaluate", "all"],
        default="all",
    )
    args = parser.parse_args()

    from src.preprocessing  import run as preprocess
    from src.segmentation   import run as segment
    from src.classification import run as classify
    from src.recommendation import run as recommend
    from src.evaluation     import run as evaluate

    steps = {
        "preprocess": preprocess,
        "segment":    segment,
        "classify":   classify,
        "recommend":  recommend,
        "evaluate":   evaluate,
    }

    if args.step == "all":
        t_start = time.time()
        for name, fn in steps.items():
            run_step(name, fn)
        total = time.time() - t_start
        print(f"\n{'='*60}")
        print(f"  PIPELINE COMPLETE  —  total time: {total:.1f}s")
        print(f"{'='*60}")
        print("Results saved to: code/results/")
    else:
        run_step(args.step, steps[args.step])


if __name__ == "__main__":
    main()
