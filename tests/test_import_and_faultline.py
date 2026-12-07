import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from import_literature import dilate, parse_certificate  # noqa: E402

from sqpack.compose import faultline as fl  # noqa: E402
from sqpack.construct.basic import grid  # noqa: E402
from sqpack.validate.certify import certify  # noqa: E402


def test_parse_and_certify_rational_witness(tmp_path):
    # n = 5, side 2 + 1/sqrt(2) approximated by a rational slightly above it; centre square at 45 deg
    # (t = tan(pi/8) = sqrt(2) - 1, given as a rational approximation).
    s = "2.70710678118655"
    c = "1.353553390593275"
    hi = "2.20710678118655"
    text = "\n".join([
        "# test witness",
        f"5 {s}",
        f"1/2 1/2 0", f"{hi} 1/2 0", f"1/2 {hi} 0", f"{hi} {hi} 0",
        f"{c} {c} 0.41421356237309503",
    ])
    f = tmp_path / "n5.cert"
    f.write_text(text)
    n, side, p = parse_certificate(f)
    assert n == 5 and p.n == 5 and abs(p.theta[4] - math.pi / 4) < 1e-12
    r = certify(dilate(p, side, 1e-13))
    assert r.ok and r.side < 2.7072


def test_grid_has_horizontal_fault_lines():
    blocks = fl.find_blocks(grid(9), 9)  # 3 x 3 grid: cuts at y = 1, 2 (and x = 1, 2)
    bottoms = sorted((b.cut, b.count) for b in blocks if b.orient == "bottom")
    assert bottoms == [(1.0, 3), (2.0, 6)]
