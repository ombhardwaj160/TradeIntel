"""Replay the fixed registered development recipe; never accepts an as-of date."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.quant.control import runtime
from src.intelligence.daily.state import ResearchLock
from src.intelligence.direction_research import run

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    with ResearchLock(runtime()/'phase6/experiment.lock'):run(runtime())
