"""Test configuration: puts the pipeline folder on the import path (input: none; output: none)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
