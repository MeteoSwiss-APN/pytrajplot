"""Unit tests for the map domain derived from the trajectories."""

import numpy as np
import pandas as pd
import pytest

from pytrajplot.generate_pdf import get_map_settings


def map_settings(*trajectories):
    """Return central longitude, dynamic domain and dateline crossing for (lon, lat) trajectories of equal length."""
    lon = pd.Series(np.concatenate([lon for lon, _ in trajectories]), dtype=float)
    lat = pd.Series(np.concatenate([lat for _, lat in trajectories]), dtype=float)
    central_longitude, _, domain, cross_dateline = get_map_settings(
        lon=lon, lat=lat, case="HRES", number_of_times=len(trajectories[0][0])
    )
    return central_longitude, domain, cross_dateline


def test_no_dateline_crossing():
    assert map_settings(([7, 1, -10, -30], [47, 48, 50, 55])) == (0, [-30, 7, 47, 55], False)


@pytest.mark.parametrize(
    "lon, expected_central_longitude, expected_lon_range",
    [
        ([10, -10, -100, -170, 170], -90, [-190, 10]),  # westwards
        ([130, 160, 175, 179, -150], 170, [130, 210]),  # eastwards
        ([130, 160, 179, -179, 170], 156, [130, 181]),  # back and forth
    ],
)
def test_dateline_crossing(lon, expected_central_longitude, expected_lon_range):
    central_longitude, domain, cross_dateline = map_settings((lon, [47, 50, 55, 60, 65]))
    assert cross_dateline
    assert central_longitude == expected_central_longitude
    assert domain[:2] == expected_lon_range


def test_central_longitude_zero():
    """The dateline is crossed in both directions, such that the domain is centred at 0° (used to raise an error)."""
    central_longitude, domain, cross_dateline = map_settings(
        ([5, -90, -175, 178], [47, 50, 55, 60]),
        ([5, 90, 175, -178], [47, 50, 55, 60]),
    )
    assert cross_dateline
    assert central_longitude == 0
    assert domain[:2] == [-180, 180]


def test_longitude_jumps_at_pole_are_no_dateline_crossings():
    central_longitude, domain, cross_dateline = map_settings(
        ([7, -20, 130, -169, 178, -87, 60, 50], [47, 80, 89.9, 89.99, 89.94, 89.99, 85, 80])
    )
    assert not cross_dateline
    assert central_longitude == 0
    assert domain == [-20, 60, 47, 89.99]


def test_missing_values_are_ignored():
    central_longitude, domain, cross_dateline = map_settings(([7, np.nan, -30, np.nan], [47, np.nan, 55, np.nan]))
    assert (central_longitude, domain[:2], cross_dateline) == (0, [-30, 7], False)
