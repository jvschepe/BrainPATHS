#!/usr/bin/env python3
"""Checkout adapter for portable motif analysis; never writes inside the repository."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from brainpaths.motifs.general_cli import main

if __name__=='__main__':
    # Handle normal and --out= syntax. The parser also rejects unknown arguments.
    args=sys.argv[1:]
    for i,arg in enumerate(args):
        if arg=='--out' and i+1<len(args):out=args[i+1]
        elif arg.startswith('--out='):out=arg.split('=',1)[1]
        else:continue
        if Path(out).resolve().is_relative_to(ROOT):raise SystemExit('Output must be outside the repository')
    raise SystemExit(main(args))
