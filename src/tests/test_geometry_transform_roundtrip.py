from __future__ import annotations

import unittest

from _bootstrap_src_path import bootstrap_src_path

bootstrap_src_path()

from rnx2vtx.geometry.coords import BLH  # noqa: E402
from rnx2vtx.geometry.transform import BLH2ECEF, ECEF2BLH, ECEF2ENU  # noqa: E402
from rnx2vtx.geometry.wgs import EllipsoidWGS84  # noqa: E402


class TestEcefBlhRoundtrip(unittest.TestCase):
    """
    測地変換のテスト
    """

    def test_roundtrip_typical_point(self) -> None:
        ell = EllipsoidWGS84()

        # 例：日本付近（適当な点）。高さは楕円体高のつもりで扱う。
        blh0 = BLH(lat=35.0, lon=135.0, height=100.0)
        ecef = BLH2ECEF(blh0, ell)
        blh1 = ECEF2BLH(ecef, ell)

        # 角度は 1e-6 deg ≈ 0.11 m 程度。最初の目安としては十分厳しめ。
        self.assertAlmostEqual(blh1.lat, blh0.lat, places=6)
        self.assertAlmostEqual(blh1.lon, blh0.lon, places=6)

        # 高さは数値実装により誤差が出やすいので緩め。
        self.assertAlmostEqual(blh1.height, blh0.height, places=2)

    def test_roundtrip_equator(self) -> None:
        ell = EllipsoidWGS84()

        blh0 = BLH(lat=0.0, lon=0.0, height=0.0)
        ecef = BLH2ECEF(blh0, ell)
        blh1 = ECEF2BLH(ecef, ell)

        self.assertAlmostEqual(blh1.lat, blh0.lat, places=8)
        self.assertAlmostEqual(blh1.lon, blh0.lon, places=8)
        self.assertAlmostEqual(blh1.height, blh0.height, places=3)

class TestEcefEnuRoundtrip(unittest.TestCase):
    """
    ECEF から ENU への変換とその逆変換のテスト
    """
    
    def test_roundtrip_typical_point_case1(self) -> None:
        ell = EllipsoidWGS84()
        blh1 = BLH(lat=35.0, lon=135.0, height=100.0)
        blh2 = BLH(lat=35.0, lon=135.0, height=200.0)
        enu = ECEF2ENU(BLH2ECEF(blh1, ell), BLH2ECEF(blh2, ell))

        self.assertAlmostEqual(enu.E, 0.0, places=6)
        self.assertAlmostEqual(enu.N, 0.0, places=6)
        self.assertAlmostEqual(enu.U, 100.0, places=6)
    
    def test_roundtrip_typical_point_case2(self) -> None:
        ell = EllipsoidWGS84()
        blh1 = BLH(lat=35.0, lon=135.0, height=100.0)
        blh2 = BLH(lat=35.0, lon=136.0, height=1000.0)
        enu = ECEF2ENU(BLH2ECEF(blh1, ell), BLH2ECEF(blh2, ell))

        self.assertAlmostEqual(enu.E, 91297.0, places=-1)
        self.assertAlmostEqual(enu.N, 457.0, places=-1)
        self.assertAlmostEqual(enu.U, 247.0, places=-1)

if __name__ == "__main__":
    unittest.main()

