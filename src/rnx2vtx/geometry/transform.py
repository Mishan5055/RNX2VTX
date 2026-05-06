from __future__ import annotations
from .coords import ECEF, BLH
from .wgs import Ellipsoid
import math

def ECEF2BLH(ecef: ECEF, ellipsoid: Ellipsoid) -> BLH:
    '''
    Description:
        Convert ECEF to BLH
    Args:
        ecef: ECEF coordinates [m]
        ellipsoid: Ellipsoid [WGS84]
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

def BLH2ECEF(blh: BLH, ellipsoid: Ellipsoid) -> ECEF:
    '''
    Description:
        Convert BLH to ECEF
    Args:
        blh: BLH coordinates [deg, deg, m]
        ellipsoid: Ellipsoid [WGS84]
    Returns:
        ECEF coordinates [m]
    '''
    e2 = ellipsoid.flattening * (2 - ellipsoid.flattening)
    n = ellipsoid.semi_major_axis / math.sqrt(1 - e2 * math.sin(math.radians(blh.lat))**2)

    X = (n + blh.height) * math.cos(math.radians(blh.lat)) * math.cos(math.radians(blh.lon))
    Y = (n + blh.height) * math.cos(math.radians(blh.lat)) * math.sin(math.radians(blh.lon))
    Z = (n * (1 - e2) + blh.height) * math.sin(math.radians(blh.lat))
    return ECEF(X=X, Y=Y, Z=Z)
