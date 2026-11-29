"""Compatibility import; implementation lives in raglab.datasets.schema."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("raglab.datasets.schema")
