from __future__ import annotations

import time
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashteamstats,
    playergamelog,
    scoreboardv2,
    teamgamelog,
)
from nba_api.stats.static import teams
from nba_api.stats.endpoints import commonteamroster
from nba_api.stats.static import players as static_players


# ----------------------------
# Rate limiting and retries
# ----------------------------


@dataclass
class RetryConfig:
    max_attempts: int = 5
    base_delay_seconds: float = 1.0
    backoff_factor: float = 2.0
    jitter_fraction: float = 0.25  # up to +/-25% jitter


class RateLimiter:
    """Simple process-wide rate limiter.

    Ensures a minimum interval between outbound NBA API calls.
    """

    def __init__(self, min_interval_seconds: float = 0.7):
        self.min_interval_seconds = min_interval_seconds
        self._last_call_monotonic = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_call_monotonic
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_call_monotonic = time.monotonic()


_rate_limiter = RateLimiter(min_interval_seconds=0.7)
_retry_config = RetryConfig()


def _with_retries(func, *, description: str = "NBA API call"):
    """Execute a callable with retries, exponential backoff, and jitter."""

    def wrapper(*args, **kwargs):
        attempt = 0
        while True:
            attempt += 1
            try:
                _rate_limiter.wait()
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - we want to catch all client exceptions
                if attempt >= _retry_config.max_attempts:
                    # Give up
                    raise RuntimeError(f"{description} failed after {_retry_config.max_attempts} attempts: {exc}") from exc
                # Backoff with jitter
                base = _retry_config.base_delay_seconds * (_retry_config.backoff_factor ** (attempt - 1))
                jitter = base * _retry_config.jitter_fraction
                sleep_for = base + random.uniform(-jitter, jitter)
                time.sleep(max(0.1, sleep_for))

    return wrapper


# ----------------------------
# Static helpers and mappings
# ----------------------------


@lru_cache(maxsize=1)
def _team_id_maps() -> Tuple[Dict[str, int], Dict[int, str]]:
    abbrev_to_id: Dict[str, int] = {}
    id_to_abbrev: Dict[int, str] = {}
    for t in teams.get_teams():
        abbr = t.get("abbreviation", "").upper()
        tid = int(t["id"])  # type: ignore[index]
        abbrev_to_id[abbr] = tid
        id_to_abbrev[tid] = abbr
    return abbrev_to_id, id_to_abbrev


def get_team_id_by_abbreviation(team_abbreviation: str) -> Optional[int]:
    abbrev_to_id, _ = _team_id_maps()
    return abbrev_to_id.get(team_abbreviation.upper())


def get_team_abbreviation_by_id(team_id: int) -> Optional[str]:
    _, id_to_abbrev = _team_id_maps()
    return id_to_abbrev.get(team_id)


# ----------------------------
# Scoreboard / Games
# ----------------------------


def _format_mmddyyyy(dt: pd.Timestamp) -> str:
    return dt.strftime("%m/%d/%Y")


@lru_cache(maxsize=7)
def get_games_for_date(date_str_mmddyyyy: str) -> pd.DataFrame:
    """Return games for the given date string (mm/dd/YYYY). Cached for a week.

    Columns: game_id, home_team_id, home_abbreviation, away_team_id, away_abbreviation, matchup
    """

    @_with_retries
    def call():
        resp = scoreboardv2.ScoreboardV2(game_date=date_str_mmddyyyy)
        return resp

    resp = call()
    game_header = resp.get_data_frames()[0]
    if game_header.empty:
        return pd.DataFrame(columns=[
            "game_id",
            "home_team_id",
            "home_abbreviation",
            "away_team_id",
            "away_abbreviation",
            "matchup",
        ])

    _, id_to_abbrev = _team_id_maps()
    out = game_header[["GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID"]].copy()
    out.rename(columns={
        "GAME_ID": "game_id",
        "HOME_TEAM_ID": "home_team_id",
        "VISITOR_TEAM_ID": "away_team_id",
    }, inplace=True)
    out["home_abbreviation"] = out["home_team_id"].map(id_to_abbrev)
    out["away_abbreviation"] = out["away_team_id"].map(id_to_abbrev)
    out["matchup"] = out["away_abbreviation"] + " @ " + out["home_abbreviation"]
    return out


def get_today_games(est_now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    now_est = est_now.tz_convert("US/Eastern") if est_now is not None else pd.Timestamp.now(tz="US/Eastern")
    date_str = _format_mmddyyyy(now_est)
    return get_games_for_date(date_str)


# ----------------------------
# Rosters and players
# ----------------------------


@lru_cache(maxsize=64)
def get_team_roster(team_id: int, season: str = "2024-25") -> pd.DataFrame:
    @_with_retries
    def call():
        return commonteamroster.CommonTeamRoster(team_id=team_id, season=season)

    resp = call()
    df = resp.get_data_frames()[0].copy() if resp.get_data_frames() else pd.DataFrame()
    if df.empty:
        return df
    want_cols = {
        "PLAYER": "player",
        "PLAYER_ID": "player_id",
        "NUM": "number",
        "POSITION": "position",
    }
    out = df.rename(columns=want_cols)
    return out[[c for c in want_cols.values() if c in out.columns]].copy()


@lru_cache(maxsize=2048)
def get_player_id_by_name(player_name: str) -> Optional[int]:
    """Best-effort fuzzy lookup by full name; returns first exact-insensitive match else None."""
    name_norm = player_name.strip().lower()
    matches = [p for p in static_players.get_players() if p.get("full_name", "").strip().lower() == name_norm]
    if matches:
        return int(matches[0]["id"])  # type: ignore[index]
    return None


def get_team_name_by_abbreviation(team_abbreviation: str) -> Optional[str]:
    """Return the full team name (e.g., "Los Angeles Lakers") for an abbreviation like "LAL"."""
    abbr = team_abbreviation.strip().upper()
    for t in teams.get_teams():
        if t.get("abbreviation", "").upper() == abbr:
            return t.get("full_name") or t.get("nickname") or abbr
    return None


# ----------------------------
# Opponent defense by venue
# ----------------------------


def _opponent_defense_raw(location: str, season: str, season_type: str) -> pd.DataFrame:
    location = location.capitalize()  # Home / Road

    @_with_retries
    def call():
        return leaguedashteamstats.LeagueDashTeamStats(
            measure_type_detailed_defense="Opponent",
            per_mode_detailed="PerGame",
            location_nullable=location,
            season=season,
            season_type_all_star=season_type,
        )

    resp = call()
    df = resp.get_data_frames()[0].copy()
    return df


@lru_cache(maxsize=8)
def get_opponent_defense_rankings(location: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """Return opponent team stats allowed by venue (per game).

    Includes: OPP_FGA, OPP_REB, OPP_AST, OPP_FG3A (3PA), and PACE, plus team/venue.
    """

    df = _opponent_defense_raw(location=location, season=season, season_type=season_type)
    if df.empty:
        return df

    # Standardize expected columns
    cols = {"TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team_abbreviation"}
    out = df.rename(columns=cols)
    # Do not backfill team abbreviations; surface data as provided by API

    # Map possible column names
    def pick(*candidates: str) -> str:
        for c in candidates:
            if c in out.columns:
                return c
        return candidates[0]

    opp_fga = pick("OPP_FGA", "FGA")
    opp_reb = pick("OPP_REB", "REB")
    opp_ast = pick("OPP_AST", "AST")
    opp_fg3a = pick("OPP_FG3A", "FG3A")  # 3PA
    pace_col = pick("PACE",)

    for c in [opp_fga, opp_reb, opp_ast, opp_fg3a, pace_col]:
        if c not in out.columns:
            out[c] = 0.0

    out["VENUE"] = location.capitalize()

    # Build return columns only for those that exist (no fallback)
    return_cols = []
    if "team_abbreviation" in out.columns:
        return_cols.append("team_abbreviation")
    if "team_id" in out.columns:
        return_cols.append("team_id")
    return_cols += [c for c in [opp_fga, opp_reb, opp_ast, opp_fg3a, pace_col] if c in out.columns]
    if "VENUE" in out.columns:
        return_cols.append("VENUE")
    return out[return_cols].copy()


@lru_cache(maxsize=4)
def get_opponent_defense_overall(season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """Return league-wide Opponent stats allowed per game (all venues).

    Includes common OPP_* columns such as OPP_PTS, OPP_REB, OPP_AST, OPP_FGA, OPP_FG3A, OPP_FTA.
    """

    @_with_retries
    def call():
        return leaguedashteamstats.LeagueDashTeamStats(
            measure_type_detailed_defense="Opponent",
            per_mode_detailed="PerGame",
            season=season,
            season_type_all_star=season_type,
        )

    resp = call()
    df = resp.get_data_frames()[0].copy() if resp.get_data_frames() else pd.DataFrame()
    if df.empty:
        return df
    out = df.rename(columns={"TEAM_ABBREVIATION": "team_abbreviation", "TEAM_ID": "team_id"})

    # Ensure team_abbreviation exists for downstream joins
    if "team_abbreviation" not in out.columns:
        if "TEAM_ABBREVIATION" in df.columns:
            out["team_abbreviation"] = df["TEAM_ABBREVIATION"]
        elif "team_id" in out.columns:
            out["team_abbreviation"] = out["team_id"].apply(lambda x: get_team_abbreviation_by_id(int(x)) if pd.notna(x) else None)

    # Ensure expected OPP_* columns exist even if missing in response
    expected = [
        "OPP_PTS",
        "OPP_REB",
        "OPP_AST",
        "OPP_FGA",
        "OPP_FG3A",
        "OPP_FTA",
    ]
    for c in expected:
        if c not in out.columns:
            # fallback to common alternate names if present
            alt = c.replace("OPP_", "")
            if alt in out.columns:
                out[c] = out[alt]
            else:
                out[c] = 0.0

    keep_cols = [c for c in ["team_abbreviation", "team_id"] + expected if c in out.columns]
    return out[keep_cols].copy()


def build_opponent_rankings_for_stat(stat: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """Build opponent rankings (1 = stingiest/lowest allowed) for a given stat key.

    stat: one of "PTS", "REB", "AST", "FGA", "FG3A", "FTA"
    Returns DataFrame with columns: team_abbreviation, value, rank
    """

    stat = stat.strip().upper()
    opp_col = f"OPP_{stat}"
    df = get_opponent_defense_overall(season=season, season_type=season_type)
    if df.empty or opp_col not in df.columns:
        return pd.DataFrame(columns=["team_abbreviation", "value", "rank"])  # empty
    # Guarantee team_abbreviation column exists before subsetting
    if "team_abbreviation" not in df.columns:
        if "TEAM_ABBREVIATION" in df.columns:
            df = df.rename(columns={"TEAM_ABBREVIATION": "team_abbreviation"})
        elif "team_id" in df.columns:
            df["team_abbreviation"] = df["team_id"].apply(lambda x: get_team_abbreviation_by_id(int(x)) if pd.notna(x) else None)
        else:
            df["team_abbreviation"] = None
    # Filter to valid NBA team abbreviations
    valid_abbrs = {t.get("abbreviation", "").upper() for t in teams.get_teams()}
    df["team_abbreviation"] = df["team_abbreviation"].astype(str).str.upper()
    df = df[df["team_abbreviation"].isin(valid_abbrs)]

    # Group by team to deduplicate and compute per-team value
    grouped = df.groupby("team_abbreviation", as_index=False)[opp_col].mean()
    out = grouped.rename(columns={opp_col: "value"})
    out.sort_values("value", inplace=True)  # lower allowed = better defense
    out["rank"] = range(1, len(out) + 1)
    return out


# ----------------------------
# Team Advanced by venue (Pace, Defensive Rating)
# ----------------------------


@lru_cache(maxsize=8)
def get_team_advanced_by_venue(location: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    """Return team advanced metrics by venue (PACE, DEF_RATING).

    Columns returned (where available): team_abbreviation, team_id, PACE, DEF_RATING, VENUE
    """

    location = location.capitalize()

    @_with_retries
    def call():
        return leaguedashteamstats.LeagueDashTeamStats(
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            location_nullable=location,
            season=season,
            season_type_all_star=season_type,
        )

    resp = call()
    df = resp.get_data_frames()[0].copy() if resp.get_data_frames() else pd.DataFrame()
    if df.empty:
        return df

    out = df.rename(columns={"TEAM_ABBREVIATION": "team_abbreviation", "TEAM_ID": "team_id"})

    # Ensure expected columns exist
    for c in ["PACE", "DEF_RATING"]:
        if c not in out.columns:
            # Some API variants may use DEF_RATING or DEFRTG; attempt common aliases
            if c == "DEF_RATING" and "DEFRTG" in out.columns:
                out["DEF_RATING"] = out["DEFRTG"]
            else:
                out[c] = 0.0

    out["VENUE"] = location

    keep_cols = [c for c in ["team_abbreviation", "team_id", "PACE", "DEF_RATING", "VENUE"] if c in out.columns]
    return out[keep_cols].copy()


def get_team_venue_metrics(team_abbreviation: str, location: str, season: str = "2024-25", season_type: str = "Regular Season") -> Dict[str, float]:
    """Return a dict with pace/defensive rating and their ranks for a team at a venue.

    Keys: pace, pace_rank, def_rating, def_rank
    """

    df = get_team_advanced_by_venue(location=location, season=season, season_type=season_type).copy()
    if df.empty:
        return {"pace": 0.0, "pace_rank": 0, "def_rating": 0.0, "def_rank": 0}

    # Rank: pace descending (higher = faster = rank 1), def_rating ascending (lower = better = rank 1)
    try:
        df["pace_rank"] = df["PACE"].rank(ascending=False, method="min").astype(int)
    except Exception:
        df["pace_rank"] = 0
    try:
        df["def_rank"] = df["DEF_RATING"].rank(ascending=True, method="min").astype(int)
    except Exception:
        df["def_rank"] = 0

    row = df[df["team_abbreviation"] == team_abbreviation.upper()]
    if row.empty:
        return {"pace": 0.0, "pace_rank": 0, "def_rating": 0.0, "def_rank": 0}

    pace = float(row.iloc[0].get("PACE", 0.0))
    pace_rank = int(row.iloc[0].get("pace_rank", 0))
    def_rating = float(row.iloc[0].get("DEF_RATING", 0.0))
    def_rank = int(row.iloc[0].get("def_rank", 0))
    return {"pace": pace, "pace_rank": pace_rank, "def_rating": def_rating, "def_rank": def_rank}

# ----------------------------
# Player game logs and splits
# ----------------------------


def _is_home_from_matchup(matchup: str) -> bool:
    # Per requirement: " vs. " = home, " @ " = away
    return " vs. " in matchup


def get_opponent_abbreviation_from_matchup(matchup: str) -> Optional[str]:
    """Given a MATCHUP like "LAL vs. BOS" or "LAL @ BOS", return the opponent abbreviation (e.g., "BOS")."""
    if not isinstance(matchup, str) or not matchup:
        return None
    # Format: "AAA vs. BBB" or "AAA @ BBB"
    parts = matchup.split(" ")
    # Expect form: [TEAM, (vs.|@), OPP]
    if len(parts) >= 3:
        return parts[-1]
    return None


@lru_cache(maxsize=64)
def get_player_game_log(player_id: int, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    @_with_retries
    def call():
        return playergamelog.PlayerGameLog(player_id=player_id, season=season, season_type_all_star=season_type)

    resp = call()
    df = resp.get_data_frames()[0].copy()
    if df.empty:
        return df
    # Normalize
    # Ensure columns we need exist
    for c in ["PTS", "REB", "AST", "FGA", "FG3A", "FTA", "FG3M", "MATCHUP", "GAME_DATE", "WL", "GAME_ID"]:
        if c not in df.columns:
            if c in ("PTS", "REB", "AST", "FGA", "FG3A", "FTA", "FG3M"):
                df[c] = 0
            else:
                df[c] = ""

    df["IS_HOME"] = df["MATCHUP"].apply(_is_home_from_matchup)
    # Derived metrics
    pts = df["PTS"].astype(float)
    reb = df["REB"].astype(float)
    ast = df["AST"].astype(float)
    fg3m = df["FG3M"].astype(float)
    df["PR"] = pts + reb
    df["PA"] = pts + ast
    df["RA"] = reb + ast
    df["PRA"] = pts + reb + ast
    df["FG3M"] = fg3m
    # Parse GAME_DATE to datetime and sort descending (most recent first)
    try:
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    except Exception:
        pass
    df.sort_values("GAME_DATE", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _last_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df.tail(n).copy()


def _split_averages(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    if df.empty:
        return {"home": {}, "away": {}}
    home = df[df["IS_HOME"]]
    away = df[~df["IS_HOME"]]

    def agg(x: pd.DataFrame) -> Dict[str, float]:
        if x.empty:
            return {"games": 0}
        return {
            "games": int(len(x)),
            "pts": float(x["PTS"].mean()),
            "reb": float(x["REB"].mean()),
            "ast": float(x["AST"].mean()),
            "fg3m": float(x["FG3M"].mean()) if "FG3M" in x.columns else 0.0,
            "pr": float(x["PR"].mean()) if "PR" in x.columns else float(x["PTS"].mean() + x["REB"].mean()),
            "pa": float(x["PA"].mean()) if "PA" in x.columns else float(x["PTS"].mean() + x["AST"].mean()),
            "ra": float(x["RA"].mean()) if "RA" in x.columns else float(x["REB"].mean() + x["AST"].mean()),
            "pra": float(x["PRA"].mean()),
        }

    return {"home": agg(home), "away": agg(away)}


def get_player_splits(player_id: int, season: str = "2024-25", season_type: str = "Regular Season") -> Dict[str, Dict[str, Dict[str, float]]]:
    """Return home/away averages for season, last10, last5.

    Structure:
    {
      "season": {"home": {...}, "away": {...}},
      "last10": {"home": {...}, "away": {...}},
      "last5":  {"home": {...}, "away": {...}},
    }
    """

    df = get_player_game_log(player_id=player_id, season=season, season_type=season_type)
    season_split = _split_averages(df)
    last10_split = _split_averages(_last_n(df, 10))
    last5_split = _split_averages(_last_n(df, 5))
    return {"season": season_split, "last10": last10_split, "last5": last5_split}


# ----------------------------
# Team game logs (optional helper)
# ----------------------------


@lru_cache(maxsize=128)
def get_team_game_log(team_abbreviation: str, season: str) -> pd.DataFrame:
    team_id = get_team_id_by_abbreviation(team_abbreviation)
    if team_id is None:
        return pd.DataFrame()

    @_with_retries
    def call():
        return teamgamelog.TeamGameLog(team_id=team_id, season=season)

    response = call()
    df = response.get_data_frames()[0].copy()
    df.columns = [c.lower() for c in df.columns]
    return df


def get_game_score(game_id: str, team_abbreviation: str, opponent_abbreviation: str, season: str) -> Optional[str]:
    """Return a score string like "123-115" from TEAM perspective for a given game_id.

    Returns None if not found.
    """
    if not game_id:
        return None
    team_df = get_team_game_log(team_abbreviation, season)
    opp_df = get_team_game_log(opponent_abbreviation, season)
    if team_df.empty or opp_df.empty:
        return None
    trow = team_df[team_df.get("game_id") == game_id]
    orow = opp_df[opp_df.get("game_id") == game_id]
    if trow.empty or orow.empty:
        return None
    try:
        tpts = int(trow.iloc[0].get("pts", 0))
        opts = int(orow.iloc[0].get("pts", 0))
        return f"{tpts}-{opts}"
    except Exception:
        return None



