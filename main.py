"""Scan a GitHub repository or a local file, and print what was found.

Examples:
    python main.py https://github.com/pallets/itsdangerous
    python main.py docs/01-product.md
"""

import sys
from pathlib import Path

from app.chunking import build_repo_map, chunk_file
from app.scanner import (
    ScanError,
    TransientScanError,
    parse_github_url,
    scan_github,
    scan_upload,
)
from app.settings import Settings


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    source = sys.argv[1]
    settings = Settings()

    try:
        if "://" in source:
            result = scan_github(parse_github_url(source), settings)
        else:
            path = Path(source)
            result = scan_upload(path.name, path.read_bytes(), settings)
    except (ScanError, TransientScanError) as error:
        print(f"{error.code}: {error.message}", file=sys.stderr)
        return 1

    chunks = [chunk for file in result.files for chunk in chunk_file(file)]

    if result.commit_sha:
        print(f"commit: {result.commit_sha}")
    print(result.report.model_dump_json(indent=2))
    print(f"chunks: {len(chunks)}")
    print()
    print(build_repo_map(result.files, chunks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
