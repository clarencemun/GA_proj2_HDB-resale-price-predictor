"""Great-circle distances."""
import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between points given in decimal degrees. Broadcasts."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def distance_matrix_m(lat_a, lon_a, lat_b, lon_b):
    """Pairwise distances in metres, shape (len(a), len(b))."""
    return haversine_m(
        np.asarray(lat_a)[:, None], np.asarray(lon_a)[:, None],
        np.asarray(lat_b)[None, :], np.asarray(lon_b)[None, :],
    )
