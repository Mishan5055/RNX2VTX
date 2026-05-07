from __future__ import annotations
from .coords import ECEF, BLH, ENU
from .wgs import EllipsoidWGS84
import math

def ECEF2BLH(ecef: ECEF, ellipsoid: EllipsoidWGS84) -> BLH:
    '''
    Description:
        Convert ECEF to BLH
    Args:
        ecef: ECEF coordinates [m]
        ellipsoid: EllipsoidWGS84 [WGS84]
    Returns:
        BLH coordinates [deg, deg, m]
    '''
    p = math.sqrt(ecef.X**2 + ecef.Y**2)
    theta = math.atan2(ecef.Z * ellipsoid.semi_major_axis, p * ellipsoid.semi_minor_axis)
    e2 = ellipsoid.flattening * (2 - ellipsoid.flattening)
    e2_prime = e2 / (1 - e2)

    lon = math.degrees(
            math.atan2(ecef.Y, ecef.X)
    )
    lat = math.degrees(
        math.atan2(
            ecef.Z + e2_prime * ellipsoid.semi_minor_axis * math.sin(theta)**3,
            p - e2 * ellipsoid.semi_major_axis * math.cos(theta)**3
        )
    )
    
    n = ellipsoid.semi_major_axis / math.sqrt(1 - e2 * math.sin(math.radians(lat))**2)
    height = (p/math.cos(math.radians(lat))) - n
    return BLH(lat=lat, lon=lon, height=height)

def BLH2ECEF(blh: BLH, ellipsoid: EllipsoidWGS84) -> ECEF:
    '''
    Description:
        Convert BLH to ECEF
    Args:
        blh: BLH coordinates [deg, deg, m]
        ellipsoid: EllipsoidWGS84  [WGS84]
    Returns:
        ECEF coordinates [m]
    '''
    e2 = ellipsoid.flattening * (2 - ellipsoid.flattening)
    n = ellipsoid.semi_major_axis / math.sqrt(1 - e2 * math.sin(math.radians(blh.lat))**2)

    X = (n + blh.height) * math.cos(math.radians(blh.lat)) * math.cos(math.radians(blh.lon))
    Y = (n + blh.height) * math.cos(math.radians(blh.lat)) * math.sin(math.radians(blh.lon))
    Z = (n * (1 - e2) + blh.height) * math.sin(math.radians(blh.lat))
    return ECEF(X=X, Y=Y, Z=Z)

def ECEF2ENU(base: ECEF, target: ECEF) -> ENU:
    '''
    Description:
        Convert ECEF to ENU
    Args:
        base: Base ECEF coordinates [m]
        target: Target ECEF coordinates [m]
    Returns:
        ENU coordinates [m]
    '''
    # ENU の回転は「基準点（base）の緯度経度」で決まる。
    d = target - base
    blh = ECEF2BLH(base, EllipsoidWGS84())

    lam = math.radians(blh.lon)  # longitude [rad]
    phi = math.radians(blh.lat)  # latitude [rad]

    c_l, s_l = math.cos(lam), math.sin(lam)
    c_b, s_b = math.cos(phi), math.sin(phi)

    enu_x = -s_l * d.X + c_l * d.Y
    enu_y = -s_b * c_l * d.X - s_b * s_l * d.Y + c_b * d.Z
    enu_z = c_b * c_l * d.X + c_b * s_l * d.Y + s_b * d.Z
    return ENU(E=enu_x, N=enu_y, U=enu_z)