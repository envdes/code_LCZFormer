#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.argv = [sys.argv[0], "--model-type", "lstnet", *sys.argv[1:]]

from baseline.inference_lcz import main

if __name__ == "__main__":
    main()
