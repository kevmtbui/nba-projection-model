"""Static NBA arenas: coordinates, IANA timezone, elevation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Statute miles. Same building is 0; LA–SF is roughly 340–380.
EARTH_RADIUS_MILES = 3958.7613

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Arena:
    """One building. Neutral sites have team_id None."""

    name: str
    team_id: int | None
    latitude: float
    longitude: float
    timezone: str
    elevation_ft: float


def normalize_arena(name: str | None) -> str | None:
    """Lowercase key: punctuation becomes a single space."""
    if name is None:
        return None
    key = _NON_ALNUM.sub(" ", name.lower()).strip()
    return key or None


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle miles between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    chord = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_MILES * math.asin(math.sqrt(chord))


def lookup_arena(name: str | None) -> Arena | None:
    """Resolve a raw games.arena string. Unknown names are None."""
    key = normalize_arena(name)
    if key is None:
        return None
    return _BY_KEY.get(key)


def home_arena(team_id: int) -> Arena | None:
    """Current home building for an NBA team id."""
    return _BY_TEAM.get(int(team_id))


def _register(arena: Arena, aliases: tuple[str, ...], *, home: bool) -> None:
    keys = {normalize_arena(arena.name), *(normalize_arena(alias) for alias in aliases)}
    for key in keys:
        if key is not None:
            _BY_KEY[key] = arena
    if home and arena.team_id is not None:
        _BY_TEAM[arena.team_id] = arena


_BY_KEY: dict[str, Arena] = {}
_BY_TEAM: dict[int, Arena] = {}

# name, team_id, lat, lon, tz, elevation_ft, aliases. team_id None is neutral.
_ARENA_ROWS: tuple[tuple[str, int | None, float, float, str, float, tuple[str, ...]], ...] = (
    ("State Farm Arena", 1610612737, 33.7573, -84.3963, "America/New_York", 1050.0, ("Philips Arena",)),
    ("TD Garden", 1610612738, 42.3662, -71.0621, "America/New_York", 20.0, ()),
    ("Barclays Center", 1610612751, 40.6826, -73.9754, "America/New_York", 30.0, ()),
    ("Spectrum Center", 1610612766, 35.2251, -80.8392, "America/New_York", 750.0, ("Time Warner Cable Arena",)),
    ("United Center", 1610612741, 41.8807, -87.6742, "America/Chicago", 595.0, ()),
    ("Rocket Mortgage FieldHouse", 1610612739, 41.4965, -81.6882, "America/New_York", 660.0, ("Quicken Loans Arena",)),
    ("American Airlines Center", 1610612742, 32.7905, -96.8103, "America/Chicago", 430.0, ()),
    ("Ball Arena", 1610612743, 39.7487, -105.0077, "America/Denver", 5280.0, ("Pepsi Center",)),
    ("Little Caesars Arena", 1610612765, 42.3411, -83.0552, "America/Detroit", 600.0, ()),
    ("Chase Center", 1610612744, 37.7680, -122.3877, "America/Los_Angeles", 10.0, ()),
    ("Toyota Center", 1610612745, 29.7508, -95.3621, "America/Chicago", 50.0, ()),
    ("Gainbridge Fieldhouse", 1610612754, 39.7640, -86.1555, "America/Indiana/Indianapolis", 715.0, ("Bankers Life Fieldhouse",)),
    ("Intuit Dome", 1610612746, 33.9442, -118.3430, "America/Los_Angeles", 100.0, ()),
    ("Crypto.com Arena", 1610612747, 34.0430, -118.2673, "America/Los_Angeles", 270.0, ("Staples Center",)),
    ("FedExForum", 1610612763, 35.1382, -90.0506, "America/Chicago", 280.0, ()),
    ("Kaseya Center", 1610612748, 25.7814, -80.1870, "America/New_York", 10.0, ("FTX Arena", "AmericanAirlines Arena")),
    ("Fiserv Forum", 1610612749, 43.0451, -87.9172, "America/Chicago", 600.0, ()),
    ("Target Center", 1610612750, 44.9795, -93.2761, "America/Chicago", 840.0, ()),
    ("Smoothie King Center", 1610612740, 29.9490, -90.0821, "America/Chicago", 5.0, ("New Orleans Arena",)),
    ("Madison Square Garden", 1610612752, 40.7505, -73.9934, "America/New_York", 30.0, ()),
    ("Paycom Center", 1610612760, 35.4634, -97.5151, "America/Chicago", 1200.0, ("Chesapeake Energy Arena",)),
    ("Kia Center", 1610612753, 28.5392, -81.3839, "America/New_York", 80.0, ("Amway Center",)),
    ("Wells Fargo Center", 1610612755, 39.9012, -75.1720, "America/New_York", 40.0, ()),
    ("Mortgage Matchup Center", 1610612756, 33.4457, -112.0712, "America/Phoenix", 1085.0, ("Footprint Center",)),
    ("Moda Center", 1610612757, 45.5316, -122.6668, "America/Los_Angeles", 50.0, ("Rose Garden",)),
    ("Golden 1 Center", 1610612758, 38.5802, -121.4997, "America/Los_Angeles", 30.0, ()),
    ("Frost Bank Center", 1610612759, 29.4270, -98.4375, "America/Chicago", 650.0, ("AT&T Center",)),
    ("Scotiabank Arena", 1610612761, 43.6435, -79.3791, "America/Toronto", 250.0, ("Air Canada Centre",)),
    ("Delta Center", 1610612762, 40.7683, -111.9011, "America/Denver", 4265.0, ("Vivint Arena", "Vivint Smart Home Arena")),
    ("Capital One Arena", 1610612764, 38.8981, -77.0209, "America/New_York", 25.0, ("Verizon Center",)),
    ("T-Mobile Arena", None, 36.1029, -115.1784, "America/Los_Angeles", 2001.0, ()),
    ("Arena CDMX", None, 19.4050, -99.0915, "America/Mexico_City", 7350.0, ("Mexico City Arena",)),
    ("Moody Center", None, 30.2806, -97.7305, "America/Chicago", 500.0, ()),
    ("Climate Pledge Arena", None, 47.6221, -122.3540, "America/Los_Angeles", 30.0, ()),
    ("Oracle Arena", None, 37.7503, -122.2031, "America/Los_Angeles", 20.0, ()),
    ("The O2", None, 51.5030, 0.0032, "Europe/London", 15.0, ("O2 Arena",)),
    ("Accor Arena", None, 48.8386, 2.3786, "Europe/Paris", 115.0, ()),
)

for _name, _team_id, _lat, _lon, _tz, _elev, _aliases in _ARENA_ROWS:
    _register(
        Arena(_name, _team_id, _lat, _lon, _tz, _elev),
        _aliases,
        home=_team_id is not None,
    )

NBA_TEAM_IDS = frozenset(_BY_TEAM)
