"""Download the example dataset (resources/test_data.h5ad, ~100 MB) from the GitHub release if it is missing.

Usage: python scripts/get_test_data.py
From Python: from scripts.get_test_data import ensure_test_data; path = ensure_test_data()
"""
import urllib.request
from pathlib import Path

URL = "https://github.com/Featherless-bipod/deltanmf_skill/releases/download/test-data/test_data.h5ad"
PATH = Path(__file__).resolve().parents[1] / "resources" / "test_data.h5ad"


def ensure_test_data(path=PATH, url=URL):
    path = Path(path)
    if path.exists():
        return path
    print(f"downloading test data to {path} ...", flush=True)
    tmp = path.with_suffix(".part")  # never leave a truncated file at the real path
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"could not download {url}: {e}\nDownload it by hand and save it as {path}")
    tmp.rename(path)
    return path


if __name__ == "__main__":
    print(ensure_test_data())
