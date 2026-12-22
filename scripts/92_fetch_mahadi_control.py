"""Fetch the pinned NLLP 2026 control and its upstream license."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "8b698ed4128b5c3fb7c3c36fd6044248af97bdf2"
REPOSITORY = "https://github.com/m-mahadi/bangladesh-legal-qa"
BASE = f"https://raw.githubusercontent.com/m-mahadi/bangladesh-legal-qa/{REVISION}/"
CONTROL_PATH = "07-analysis/analysis/handbuilt-control-150-short.json"
FILES = {
    "handbuilt-control-150-short.json": (CONTROL_PATH, "a8793e9694c1e76e8c044ba532e00b6d7164d348bf44eb944c195987c7034388"),
    "LICENSE.md": ("LICENSE.md", "5c0b1498b966a37c03e0785053296e26d13201788e022171e84376d4a208cc3c"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/external/mahadi_nllp2026"))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, (remote_path, expected) in FILES.items():
        destination = args.dest / name
        if destination.is_file():
            data = destination.read_bytes()
        else:
            with urlopen(BASE + remote_path, timeout=60) as stream:
                data = stream.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}: {actual}, expected {expected}")
        if not destination.exists():
            with destination.open("xb") as stream:
                stream.write(data)
        print(f"Verified {destination}")
    provenance = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "paper": "https://aclanthology.org/2026.nllp-1.24/",
        "upstream_path": CONTROL_PATH,
        "license": "CC BY 4.0 to the extent the authors own the contributions; see LICENSE.md for source-material exclusions",
    }
    path = args.dest / "source.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != provenance:
            raise ValueError(f"Existing source metadata differs: {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(provenance, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
