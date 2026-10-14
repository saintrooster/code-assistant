"""Apply database migrations, then run the site or the indexer."""

import os
import subprocess
import sys

if subprocess.call([sys.executable, "-m", "alembic", "upgrade", "head"]) != 0:
    raise SystemExit(1)
os.execvp(sys.argv[1], sys.argv[1:])
