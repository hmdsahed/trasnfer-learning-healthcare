"""Download the NHANES public-use files needed for the curated dataset.

Files are saved as XPT (SAS transport) under data/raw/nhanes/<cycle>/, which is
ignored by git. NHANES data are public domain.

Usage (from the repository root):
    python -m src.data.download_nhanes                     # default cycles
    python -m src.data.download_nhanes --cycles 2017-2018  # one cycle
    python -m src.data.download_nhanes --list              # show what would be fetched

Variables used from each component are listed in docs/feature_dictionary.md.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{suffix}.xpt"

# cycle -> (first year used in the URL, file suffix)
CYCLES = {
    "2011-2012": ("2011", "G"),
    "2013-2014": ("2013", "H"),
    "2015-2016": ("2015", "I"),
    "2017-2018": ("2017", "J"),
}
DEFAULT_CYCLES = list(CYCLES)

# component -> purpose
COMPONENTS = {
    "DEMO": "age, sex, education, survey weights and design variables",
    "BMX": "height, weight, BMI, waist",
    "BPX": "blood pressure readings (auscultatory)",
    "BPQ": "blood pressure diagnosis and medication",
    "DIQ": "diabetes diagnosis and medication",
    "GLU": "fasting plasma glucose (fasting subsample) and fasting weights",
    "GHB": "HbA1c (label sensitivity analysis only)",
    "SMQ": "smoking",
    "PAQ": "physical activity",
    "ALQ": "alcohol",
}

XPT_MAGIC = b"HEADER RECORD"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "raw" / "nhanes"


def file_url(cycle: str, component: str) -> str:
    year, suffix = CYCLES[cycle]
    return BASE_URL.format(year=year, name=component, suffix=suffix)


def download(url: str, dest: Path, retries: int = 3, timeout: int = 60) -> None:
    """Download url to dest, checking that the result is an XPT file."""
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nhanes-downloader"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 16):
                    fh.write(chunk)
            with open(tmp, "rb") as fh:
                if XPT_MAGIC not in fh.read(80):
                    raise ValueError("response is not an XPT file (the URL may have changed)")
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries or (isinstance(exc, urllib.error.HTTPError) and exc.code == 404):
                raise
            time.sleep(2 ** attempt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", nargs="+", default=DEFAULT_CYCLES, choices=list(CYCLES))
    parser.add_argument("--components", nargs="+", default=list(COMPONENTS), choices=list(COMPONENTS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--list", action="store_true", help="print the files and exit")
    args = parser.parse_args(argv)

    failures = []
    for cycle in args.cycles:
        for comp in args.components:
            url = file_url(cycle, comp)
            dest = args.out / cycle / url.rsplit("/", 1)[1]
            if args.list:
                print(f"{cycle}  {comp:<5} {url}")
                continue
            if dest.exists() and not args.force:
                print(f"skip  {dest.relative_to(args.out)} (exists)")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                download(url, dest)
                print(f"ok    {dest.relative_to(args.out)} ({dest.stat().st_size / 1e6:.1f} MB)")
            except Exception as exc:  # report and continue with the other files
                failures.append((url, exc))
                print(f"FAIL  {url}: {exc}", file=sys.stderr)

    if failures:
        print(f"\n{len(failures)} file(s) failed. Re-run to retry; existing files are skipped.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
