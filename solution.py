#!/usr/bin/env python3
"""Run the project entry point from the repository root."""
from pathlib import Path
from runpy import run_path
import sys


if __name__ == '__main__':
    scripts = Path(__file__).resolve().parent / 'scripts'
    sys.path.insert(0, str(scripts))
    run_path(str(scripts / 'solution.py'), run_name='__main__')
