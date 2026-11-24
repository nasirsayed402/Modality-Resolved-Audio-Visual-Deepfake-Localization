# Author: nasir
# Date: 2026-07-25 21:44:43
import sys
import types
from pathlib import Path

SRC = Path(__file__).resolve().parent


def load(name):
    path = SRC / f"{name}.py"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


def phase4(results=None, lavdf=None):
    p6 = load("phase6_evaluation")
    if results:
        p6.PHASE5 = Path(results) / "phase_5_optimization"
    p4, _ = p6.load_phase4()
    if lavdf:
        p4.ROOT = Path(lavdf)
    return p4, p6
