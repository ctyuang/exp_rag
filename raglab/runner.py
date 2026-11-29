"""Compatibility import; implementation lives in raglab.experiments.runner."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("raglab.experiments.runner")
