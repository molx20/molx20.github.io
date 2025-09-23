from __future__ import annotations

import os
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

from nba_data import (
    get_player_id_by_name,
    get_player_game_log,
    get_opponent_abbreviation_from_matchup,
    get_team_venue_metrics,
    build_opponent_rankings_for_stat,
    get_team_name_by_abbreviation,
    get_game_score,
)
from thread_generator import build_betting_post_prompt


try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


def _recent_performance_lines(player_id: int, team_abbr: Optional[str], season: str, season_type: str, stat_col: str) -> List[Dict[str, str]]:
    df = get_player_game_log(player_id=player_id, season=season, season_type=season_type)
    if df.empty:
        return []
    last5 = df.head(5).copy()
    out: List[Dict[str, str]] = []
    for _, row in last5.iterrows():
        matchup = str(row.get("MATCHUP", ""))
        opp = get_opponent_abbreviation_from_matchup(matchup) or ""
        date_str = ""
        try:
            dt = pd.to_datetime(row.get("GAME_DATE"))
            date_str = dt.strftime("%b %d")
        except Exception:
            date_str = str(row.get("GAME_DATE", ""))
        wl = str(row.get("WL", "")).strip()
        val_raw = row.get(stat_col, 0)
        try:
            val = int(round(float(val_raw)))
        except Exception:
            val = 0
        out.append({"date": date_str, "opp": opp, "value": str(val), "wl": wl})
    return out


def _opponent_allowances_summary(stat_key: str, opponent_abbr: Optional[str], season: str, season_type: str) -> Dict[str, float]:
    stat_key = stat_key.upper()
    df = build_opponent_rankings_for_stat(stat_key, season=season, season_type=season_type)
    if df.empty or not opponent_abbr:
        return {}
    row = df[df["team_abbreviation"] == opponent_abbr.upper()]
    if row.empty:
        return {}
    try:
        return {"value": float(row.iloc[0]["value"]), "rank": int(row.iloc[0]["rank"]) }
    except Exception:
        return {}


def generate_post_for_favorite(*,
    player_name: str,
    over_under: str,
    line_value: float,
    stat_label: str,
    team_abbreviation: Optional[str],
    opponent_abbreviation: Optional[str],
    season: str = "2024-25",
    season_type: str = "Regular Season",
    model: str = "gpt-4o-mini",
    temperature: float = 0.6,
    angle_hint: Optional[str] = None,
) -> str:
    """Generate a professional betting post for a favorited line using OpenAI."""

    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment.")
    if OpenAI is None:
        raise RuntimeError("openai package not available.")

    pid = get_player_id_by_name(player_name)
    if pid is None:
        raise RuntimeError(f"Unknown player name: {player_name}")

    # Stat label mapping to player game log column
    stat_label_norm = stat_label.strip().upper()
    stat_map = {
        "PRA": "PRA",
        "POINTS": "PTS",
        "ASSISTS": "AST",
        "REBOUNDS": "REB",
        "3PT MADE": "FG3M",
        "PR": "PR",
        "PA": "PA",
        "RA": "RA",
    }
    stat_col = stat_map.get(stat_label_norm, "PTS")

    recent_lines = _recent_performance_lines(pid, team_abbr=team_abbreviation, season=season, season_type=season_type, stat_col=stat_col)

    # Venue metrics for both sides (for grounding)
    home_metrics = get_team_venue_metrics(opponent_abbreviation or "", "Home", season=season, season_type=season_type) if opponent_abbreviation else {}
    road_metrics = get_team_venue_metrics(team_abbreviation or "", "Road", season=season, season_type=season_type) if team_abbreviation else {}

    opp_allow = _opponent_allowances_summary(stat_col if stat_col in {"PTS","REB","AST","FGA","FG3A","FTA"} else "PTS", opponent_abbr=opponent_abbreviation, season=season, season_type=season_type)

    prompt = build_betting_post_prompt(
        player_name=player_name,
        over_under=over_under,
        line_value=line_value,
        stat_label=stat_label,
        team_abbreviation=team_abbreviation,
        opponent_abbreviation=opponent_abbreviation,
        recent_lines=recent_lines,
        venue_metrics_home=home_metrics,
        venue_metrics_road=road_metrics,
        opponent_allowances=opp_allow,
    )

    if angle_hint:
        prompt += f"\n\nWrite with a slightly different angle: {angle_hint}\n"

    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": "You write professional NBA betting analysis posts. Strictly follow requested structure."},
            {"role": "user", "content": prompt},
        ],
    )
    content = resp.choices[0].message.content if resp.choices else ""
    return (content or "").strip()


