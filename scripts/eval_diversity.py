"""Compatibility CLI. Only reviewed annotations in independent manifests are eligible."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.eval import main
    main()
