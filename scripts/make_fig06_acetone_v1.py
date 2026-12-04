"""Fig. 6 (liquid acetone), v1.  See make_fig05_dcm_v1.py (shared code).  Output: out/fig06_acetone_v1.pdf."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fig05_dcm_v1 import main
if __name__ == '__main__':
    main('aco')
