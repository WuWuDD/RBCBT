import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.utils.io import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Path to results.jsonl")
    parser.add_argument("--id", required=True)
    args = parser.parse_args()
    for row in read_jsonl(args.run):
        if row.get("id") == args.id:
            print(json.dumps(row, ensure_ascii=False, indent=2))
            return
    raise SystemExit(f"Instance not found: {args.id}")


if __name__ == "__main__":
    main()

