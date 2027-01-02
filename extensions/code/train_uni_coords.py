import numpy as np
from gnnrnn.data import IBM_PATCHES, _ibm_coords
import common
def coords(patch, T):
    c = _ibm_coords(*IBM_PATCHES[patch], T, rotate=True).astype(float)
    c[:, 0] = c[:, 0].max() - c[:, 0]                 # mirror: sectors match Stim's rotated memory graph
    return c


