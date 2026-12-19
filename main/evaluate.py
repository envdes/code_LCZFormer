"""Unified evaluation of LCZ prediction parquet files."""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--dataset-root", "--datapath", dest="dataset_root", required=True)
    p.add_argument("--output-csv", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--has-timestamps", action="store_true")
    p.add_argument("--split", default="test", help="Parquet split of the predictions (e.g. future_2070to2074_test)")
    a = p.parse_args()
    for path in (a.output_csv, a.output_json):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).with_name("compute_city_lcz_rmse_mess.py")),
           "--predictions", a.predictions, "--dataset-root", a.dataset_root,
           "--output-csv", a.output_csv, "--output-json", a.output_json, "--split", a.split]
    if a.has_timestamps:
        cmd.append("--has-timestamps")
    return subprocess.call(cmd)

if __name__ == "__main__":
    sys.exit(main())
