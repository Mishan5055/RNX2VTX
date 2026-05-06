class ObsHeader:
    rinex_version: str
    station_name: str

def read_obs_header(path: str) -> ObsHeader:
    return 1