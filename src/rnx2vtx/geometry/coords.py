from __future__ import annotations
from dataclasses import dataclass

import math

@dataclass
class ECEF:
    '''
    Description:
        ECEF coordinates [m]
    Args:
        X: X coordinate [m]
        Y: Y coordinate [m]
        Z: Z coordinate [m]
    Returns:
        ECEF coordinates [m]
    '''
    X: float
    Y: float
    Z: float

    def __add__(self, other: ECEF) -> ECEF:
        '''
        Description:
            Add two ECEF coordinates
        Args:
            other: ECEF coordinates [m]
        Returns:
            ECEF coordinates [m]
        Example:
            ecef1 = ECEF(X=1000000, Y=2000000, Z=3000000)
            ecef2 = ECEF(X=1000000, Y=2000000, Z=3000000)
            ecef3 = ecef1 + ecef2
            print(ecef3)
            Output:
                ECEF(X=2000000, Y=4000000, Z=6000000)
        '''
        return ECEF(self.X + other.X, self.Y + other.Y, self.Z + other.Z)
    
    def __sub__(self, other: ECEF) -> ECEF:
        '''
        Description:
            Subtract two ECEF coordinates
        Args:
            other: ECEF coordinates [m]
        Returns:
            ECEF coordinates [m]
        Example:
            ecef1 = ECEF(X=1000000, Y=2000000, Z=3000000)
            ecef2 = ECEF(X=1000000, Y=2000000, Z=3000000)
            ecef3 = ecef1 - ecef2
            print(ecef3)
            Output:
                ECEF(X=0, Y=0, Z=0)
        '''
        return ECEF(self.X - other.X, self.Y - other.Y, self.Z - other.Z)
    
    def L2(self) -> float:
        '''
        Description:
            Calculate the L2 norm of the ECEF coordinates
        Returns:
            L2 norm [m]
        Example:
            ecef1 = ECEF(X=1000000, Y=2000000, Z=3000000)
            norm = ecef1.L2()
            print(norm)
            Output:
                3741.6573867739415
        '''
        return math.sqrt(self.X**2 + self.Y**2 + self.Z**2)

@dataclass
class BLH:
    '''
    Description:
        BLH coordinates [deg, deg, m]
    Args:
        lat: Latitude [deg]
        lon: Longitude [deg]
        height: Height [m]
    Returns:
        BLH coordinates [deg, deg, m]
    '''
    lat: float
    lon: float
    height: float

@dataclass
class ENU:
    '''
    Description:
        ENU coordinates [m]
    Args:
        E: East coordinate [m]
        N: North coordinate [m]
        U: Up coordinate [m]
    Returns:
        ENU coordinates [m]
    '''
    E: float
    N: float
    U: float