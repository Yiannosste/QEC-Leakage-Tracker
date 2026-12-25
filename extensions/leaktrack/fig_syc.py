"""Sycamore 2022: error per round as horizontal dots, my decoder next to published ones. fig_syc.py syc_test.json out.png"""
import sys; from figstyle import *
R=json.load(open(sys.argv[1])); print(json.dumps(R)[:1500])
