#!/usr/bin/env python3
"""Build a single offline HTML player from active-agent run directories."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stele3d.active.demo import build_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("demo/active-agent.html"))
    args = parser.parse_args()
    build_demo(args.runs, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
