from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

from nba_data import (
    get_today_games,
    get_opponent_defense_rankings,
    get_team_venue_metrics,
)


def _rank_series(values: pd.Series, *, ascending: bool) -> pd.Series:
    try:
        return values.rank(ascending=ascending, method="min").astype(int)
    except Exception:
        return pd.Series([0] * len(values), index=values.index)


def _allowances_for_team(df: pd.DataFrame, team_abbr: str) -> Dict[str, Tuple[float, int, int]]:
    """Return allowances and ranks for a team in df.

    Returns mapping stat -> (value, rank_most, rank_fewest)
    where rank_most ranks by descending value (1 = most allowed),
    and rank_fewest ranks by ascending (1 = fewest allowed).
    """

    if df.empty or "team_abbreviation" not in df.columns:
        return {}
    work = df.copy()
    # Normalize possible column names
    ren = {"FGA": "OPP_FGA", "REB": "OPP_REB", "AST": "OPP_AST", "FG3A": "OPP_FG3A"}
    for src, dst in ren.items():
        if src in work.columns and dst not in work.columns:
            work[dst] = work[src]

    for c in ["OPP_FGA", "OPP_REB", "OPP_AST", "OPP_FG3A"]:
        if c not in work.columns:
            work[c] = 0.0

    most_ranks = {
        "OPP_FGA": _rank_series(work["OPP_FGA"], ascending=False),
        "OPP_REB": _rank_series(work["OPP_REB"], ascending=False),
        "OPP_AST": _rank_series(work["OPP_AST"], ascending=False),
        "OPP_FG3A": _rank_series(work["OPP_FG3A"], ascending=False),
    }
    fewest_ranks = {
        "OPP_FGA": _rank_series(work["OPP_FGA"], ascending=True),
        "OPP_REB": _rank_series(work["OPP_REB"], ascending=True),
        "OPP_AST": _rank_series(work["OPP_AST"], ascending=True),
        "OPP_FG3A": _rank_series(work["OPP_FG3A"], ascending=True),
    }

    out: Dict[str, Tuple[float, int, int]] = {}
    row = work[work["team_abbreviation"] == team_abbr.upper()]
    if row.empty:
        return out
    idx = row.index[0]
    for key in ["OPP_FGA", "OPP_REB", "OPP_AST", "OPP_FG3A"]:
        val = float(work.loc[idx, key])
        out[key] = (val, int(most_ranks[key].loc[idx]), int(fewest_ranks[key].loc[idx]))
    return out


def _descriptor_for_pace(rank: int) -> str:
    if rank <= 10:
        return "fast-paced"
    if rank >= 21:
        return "controlled"
    return "moderate-paced"


def _descriptor_for_def(rank: int) -> str:
    if rank <= 10:
        return "stout defense"
    if rank >= 21:
        return "leaky defense"
    return "middling defense"


def _format_allowance_line(allow: Dict[str, Tuple[float, int, int]], *, prefer_extreme: bool = True) -> str:
    # Choose the stat with the strongest extreme (most or fewest)
    if not allow:
        return ""
    best_key = None
    best_delta = -1
    for k, (v, rank_most, rank_fewest) in allow.items():
        # Use distance from middle (15) to find more extreme
        extreme_rank = min(rank_most, rank_fewest)
        delta = 16 - extreme_rank
        if delta > best_delta:
            best_delta = delta
            best_key = k

    if best_key is None:
        return ""

    val, rank_most, rank_fewest = allow[best_key]
    label = {
        "OPP_FGA": "field-goal attempts",
        "OPP_REB": "rebounds",
        "OPP_AST": "assists",
        "OPP_FG3A": "three-point attempts",
    }[best_key]

    # Prefer framing depending on which extreme is stronger
    if rank_fewest <= rank_most:
        return f"allow just {val:.1f} {label} (#${rank_fewest} fewest)"
    else:
        return f"allow {val:.1f} {label} (#${rank_most} most)"


def _target_prop_for_allowances(allow: Dict[str, Tuple[float, int, int]], *, side_label: str) -> str:
    if not allow:
        return "Consider monitoring lines closer to tip."

    # Pick the stat with the highest 'most allowed' rank (1 is most)
    best_key = None
    best_rank = 999
    for k, (_, rank_most, _) in allow.items():
        if rank_most < best_rank:
            best_rank = rank_most
            best_key = k

    if best_key is None:
        return "Consider monitoring lines closer to tip."

    val, rank_most, rank_fewest = allow[best_key]
    if rank_most <= 5:
        if best_key == "OPP_AST":
            return f"{side_label} assists over — {val:.1f}/g allowed ({rank_most} most)"
        if best_key == "OPP_REB":
            return f"{side_label} rebounds over — {val:.1f}/g allowed ({rank_most} most)"
        if best_key == "OPP_FG3A":
            return f"{side_label} 3PT made over — {val:.1f} 3PA allowed ({rank_most} most)"
        if best_key == "OPP_FGA":
            return f"{side_label} points over — {val:.1f} FGA allowed ({rank_most} most)"
    if rank_fewest <= 5:
        if best_key == "OPP_AST":
            return f"{side_label} assists under — just {val:.1f}/g allowed ({rank_fewest} fewest)"
        if best_key == "OPP_REB":
            return f"{side_label} rebounds under — just {val:.1f}/g allowed ({rank_fewest} fewest)"
        if best_key == "OPP_FG3A":
            return f"{side_label} 3PT made under — only {val:.1f} 3PA allowed ({rank_fewest} fewest)"
        if best_key == "OPP_FGA":
            return f"{side_label} points under — only {val:.1f} FGA allowed ({rank_fewest} fewest)"
    # Default to most-allowed framing
    if best_key == "OPP_AST":
        return f"{side_label} assists over — {val:.1f}/g allowed ({rank_most} most)"
    if best_key == "OPP_REB":
        return f"{side_label} rebounds over — {val:.1f}/g allowed ({rank_most} most)"
    if best_key == "OPP_FG3A":
        return f"{side_label} 3PT made over — {val:.1f} 3PA allowed ({rank_most} most)"
    return f"{side_label} points over — {val:.1f} FGA allowed ({rank_most} most)"


def _compose_matchup_block(away: str, home: str, season: str, season_type: str) -> str:
    # Pace/def by venue
    away_metrics = get_team_venue_metrics(away, "Road", season=season, season_type=season_type)
    home_metrics = get_team_venue_metrics(home, "Home", season=season, season_type=season_type)

    away_desc = _descriptor_for_pace(away_metrics.get("pace_rank", 0))
    away_def_desc = _descriptor_for_def(away_metrics.get("def_rank", 0))
    home_desc = _descriptor_for_pace(home_metrics.get("pace_rank", 0))
    home_def_desc = _descriptor_for_def(home_metrics.get("def_rank", 0))

    # Allowances by venue
    home_def_df = get_opponent_defense_rankings("Home", season=season, season_type=season_type)
    road_def_df = get_opponent_defense_rankings("Road", season=season, season_type=season_type)
    home_allow = _allowances_for_team(home_def_df, home)
    away_allow = _allowances_for_team(road_def_df, away)

    home_allow_line = _format_allowance_line(home_allow)
    away_allow_line = _format_allowance_line(away_allow)

    # Build lines with exact numbers and ranks
    lines: List[str] = []
    lines.append(f"{away} @ {home}")
    lines.append(
        f"{away} comes in as {away_desc} on the road (Pace: {away_metrics.get('pace', 0.0):.1f}, #{away_metrics.get('pace_rank', 0)}), with a {away_def_desc} (DefRtg: {away_metrics.get('def_rating', 0.0):.1f}, #{away_metrics.get('def_rank', 0)})."
    )
    if away_allow_line:
        lines.append(f"They {away_allow_line} on the road.")

    lines.append(
        f"{home} at home is {home_desc} (Pace: {home_metrics.get('pace', 0.0):.1f}, #{home_metrics.get('pace_rank', 0)}) with a {home_def_desc} (DefRtg: {home_metrics.get('def_rating', 0.0):.1f}, #{home_metrics.get('def_rank', 0)})."
    )
    if home_allow_line:
        lines.append(f"At home they {home_allow_line}.")

    target = _target_prop_for_allowances(home_allow, side_label=f"{away}")
    lines.append(f"One stat to target: {target}")

    return "\n".join(lines).strip()


def generate_betting_thread(season: str = "2024-25", season_type: str = "Regular Season", num_matchups: int = 3, est_now: Optional[pd.Timestamp] = None) -> str:
    now_est = est_now.tz_convert("US/Eastern") if est_now is not None else pd.Timestamp.now(tz="US/Eastern")
    today_str = now_est.strftime("%B %d, %Y")

    games = get_today_games(est_now=now_est)
    blocks: List[str] = []
    hook = f"If you're betting NBA on {today_str} props today, you NEED to understand these matchup splits first… 🧵"
    blocks.append(hook)

    if games.empty:
        blocks.append("No games today. Save this and check back on the next slate.")
        return "\n\n".join(blocks)

    # Select first N matchups
    take = min(num_matchups, len(games))
    for _, row in games.head(take).iterrows():
        away = str(row.get("away_abbreviation", "")).upper()
        home = str(row.get("home_abbreviation", "")).upper()
        if not away or not home:
            continue
        blocks.append(_compose_matchup_block(away, home, season=season, season_type=season_type))

    return "\n\n".join(blocks).strip()


# ----------------------------
# Post content generation (prompt helpers)
# ----------------------------

def build_betting_post_prompt(*,
    player_name: str,
    over_under: str,
    line_value: float,
    stat_label: str,
    team_abbreviation: Optional[str],
    opponent_abbreviation: Optional[str],
    recent_lines: List[Dict[str, str]],
    venue_metrics_home: Optional[Dict[str, float]] = None,
    venue_metrics_road: Optional[Dict[str, float]] = None,
    opponent_allowances: Optional[Dict[str, float]] = None,
) -> str:
    """Construct a strict prompt for a professional NBA betting analysis post.

    Output must follow the exact format and tone requirements provided by the user.
    """

    header = "Favorite NBA Play of the Day ⭐️🏀"
    bet_line = f"{player_name} {over_under} {line_value:g} {stat_label}"

    # Compact recent performance bullets for grounding
    perf = []
    for r in recent_lines[-5:]:
        date = r.get("date", "")
        opp = r.get("opp", "")
        val = r.get("value", "")
        wl = r.get("wl", "")
        perf.append(f"- {date} vs {opp}: {val} ({wl})")
    perf_text = "\n".join(perf)

    pace_def_home = venue_metrics_home or {}
    pace_def_road = venue_metrics_road or {}

    opp_all = opponent_allowances or {}

    return (
        f"You are an expert NBA betting analyst. Write a professional, confident, data-driven post.\n"
        f"Strictly follow this format and constraints:\n\n"
        f"Header (first line): {header}\n"
        f"Second line (bet line): {bet_line}\n\n"
        f"Then write 3-4 paragraphs. Requirements: \n"
        f"- Include specific stats (defensive rating ranks, pace ranks, usage/context if evident).\n"
        f"- Reference matchup: team {team_abbreviation or ''} vs {opponent_abbreviation or ''}.\n"
        f"- Use recent performance context.\n"
        f"- End with clear reasoning why the bet should hit.\n\n"
        f"Grounding data (use naturally, don't list mechanically):\n"
        f"- Recent results (last up to 5):\n{perf_text}\n\n"
        f"- Venue metrics home: Pace {pace_def_home.get('pace', 0.0):.1f} (#{pace_def_home.get('pace_rank', 0)}), DefRtg {pace_def_home.get('def_rating', 0.0):.1f} (#{pace_def_home.get('def_rank', 0)})\n"
        f"- Venue metrics road: Pace {pace_def_road.get('pace', 0.0):.1f} (#{pace_def_road.get('pace_rank', 0)}), DefRtg {pace_def_road.get('def_rating', 0.0):.1f} (#{pace_def_road.get('def_rank', 0)})\n"
        f"- Opponent allowances (approx): {opp_all}\n\n"
        f"Style: professional, confident, concise paragraphs, no emojis except in the header, no hashtags.\n"
        f"Do not include disclaimers or call-to-actions.\n"
    )


