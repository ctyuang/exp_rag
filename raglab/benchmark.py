"""Compatibility import; implementation lives in raglab.experiments.benchmark."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("raglab.experiments.benchmark")
