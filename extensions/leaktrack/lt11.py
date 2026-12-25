"""Leak-tracking decoder, wrapper around lt11.cpp: the same sums as lt10.py, weak error classes are tested 16 at a time."""
import copy
from lt2 import lib
from lt10 import LT10
class _E:
    """lets LT10.run call the new engine under its old name"""
    def __init__(s): s.lt10=lib('lt11').lt11
class LT11(LT10):
    def prep5(s,ms=None,ps=None): super().prep5(ms,ps); s.L5=_E(); return s
    def __setstate__(s,d): s.__dict__.update(d); s.L=None; s.L3=None; s.L5=_E()
def as11(m): x=copy.copy(m); x.__class__=LT11; x.L5=_E(); return x
