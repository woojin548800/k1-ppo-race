"""Use a smaller measured offset on the approach to the ball."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from aligned import Aligned

class Center(Aligned):
    offset=.012

def make_driver(course,env_id):
    return Center(course,env_id)
