"""Noiseless data, fine step: cG1 must recover theta within 1 %, and be more accurate than dG0."""
from whoisdriving import DRIVERS, bicycle_matrices, generate, identify, relative_error, sample

A, B = bicycle_matrices()
DRV = {"normal": DRIVERS["normal"]}
DATA = generate(A, B, drivers=DRV, n_maneuvers=4)


def test_recovery_cg1():
    h = 0.01
    samples = [sample(tr, h) for tr in DATA["normal"]]
    res = identify(A, B, samples, h, "cG1")
    assert relative_error(res.theta, DRV["normal"].theta) < 0.01
    assert res.cond < 50


def test_cg1_beats_dg0():
    h = 0.05
    samples = [sample(tr, h) for tr in DATA["normal"]]
    e = {s: relative_error(identify(A, B, samples, h, s).theta, DRV["normal"].theta) for s in ("dG0", "cG1")}
    assert e["cG1"] < e["dG0"]
