from __future__ import annotations

import unittest

from _bootstrap_src_path import bootstrap_src_path

bootstrap_src_path()

from rnx2vtx.geometry.coords import ECEF  # noqa: E402


class TestECEF(unittest.TestCase):
    """
    座標クラスのテスト
    """

    def test_add(self) -> None:
        a = ECEF(X=1.0, Y=2.0, Z=3.0)
        b = ECEF(X=10.0, Y=20.0, Z=30.0)
        c = a + b
        self.assertEqual(c.X, 11.0)
        self.assertEqual(c.Y, 22.0)
        self.assertEqual(c.Z, 33.0)

    def test_sub(self) -> None:
        a = ECEF(X=1.0, Y=2.0, Z=3.0)
        b = ECEF(X=10.0, Y=20.0, Z=30.0)
        c = b - a
        self.assertEqual(c.X, 9.0)
        self.assertEqual(c.Y, 18.0)
        self.assertEqual(c.Z, 27.0)

    def test_l2_norm(self) -> None:
        a = ECEF(X=3.0, Y=4.0, Z=12.0)
        # sqrt(3^2+4^2+12^2)=13
        self.assertAlmostEqual(a.L2(), 13.0, places=12)


if __name__ == "__main__":
    unittest.main()

