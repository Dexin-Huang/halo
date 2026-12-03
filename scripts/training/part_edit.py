#!/usr/bin/env python
"""Collateral-priced part editing (halo launch part-edit CONFIG [--key=value ...]); see part_edit/run.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from part_edit.run import main  # noqa: E402

if __name__ == "__main__":
    main()
