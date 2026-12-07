"""L1 Entry: start the program and hand control to the Commander."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from orchestration import commander

if __name__ == "__main__":
    commander.launch()
