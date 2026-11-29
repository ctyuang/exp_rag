"""Compatibility import; implementation lives in raglab.datasets.legalbench."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("raglab.datasets.legalbench")
