import argparse
from pathlib import Path

import requests


NASA_TCE_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    "?query=select+kepid,ra,dec,tce_period,tce_time0bk,tce_duration,"
    "tce_depth,av_training_set+from+q1_q17_dr24_tce"
    "+where+av_training_set+in+('PC','AFP','NTP')&format=csv"
)


def download_tce(destination: Path, timeout: int = 120) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(NASA_TCE_URL, timeout=timeout)
    response.raise_for_status()
    if not response.text.strip():
        raise RuntimeError("NASA Exoplanet Archive returned an empty response")
    destination.write_bytes(response.content)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Kepler DR24 TCE table")
    parser.add_argument("--output", type=Path, default=Path("data/q1_q17_dr24_tce.csv"))
    args = parser.parse_args()
    path = download_tce(args.output)
    print(f"Downloaded {path}")


if __name__ == "__main__":
    main()
