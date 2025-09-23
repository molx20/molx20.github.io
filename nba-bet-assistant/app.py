import streamlit as st
import pandas as pd
from typing import Optional, Tuple
from nba_data import (
    get_today_games,
    get_team_abbreviation_by_id,
    get_team_id_by_abbreviation,
    get_player_id_by_name,
    get_team_roster,
    get_player_splits,
    get_player_game_log,
    get_opponent_defense_rankings,
    build_opponent_rankings_for_stat,
    get_opponent_abbreviation_from_matchup,
    get_team_name_by_abbreviation,
    get_game_score,
)
from thread_generator import generate_betting_thread
from post_generator import generate_post_for_favorite
import urllib.parse


st.set_page_config(page_title="NBA Bet Assistant", page_icon="🏀", layout="wide")

st.title("NBA Bet Assistant")
st.caption("Split-aware NBA player prop research (Home/Road + Opponent Defense)")

season = st.sidebar.text_input("Season", value="2024-25")
season_type = st.sidebar.selectbox("Season Type", ["Regular Season", "Playoffs"], index=0)

st.subheader("1) Select Today\'s Matchup")
with st.spinner("Loading today\'s games..."):
    today_games = get_today_games()
if today_games.empty:
    st.info("No games found for today. You can still explore player splits below.")
    matchup = None
else:
    matchups = [f"{row.away_abbreviation} @ {row.home_abbreviation}" for _, row in today_games.iterrows()]
    matchup = st.selectbox("Matchup", matchups)

st.subheader("2) Choose Team and Player")
left, right = st.columns(2)
with left:
    team_side = st.radio("Team side", ["Home", "Away"], horizontal=True)
    team_abbr = None
    if matchup:
        parts = matchup.split(" @ ")
        if len(parts) == 2:
            away, home = parts
            team_abbr = home if team_side == "Home" else away
    team_abbr = st.text_input("Team Abbreviation", value=(team_abbr or "LAL")).upper()
    player_name = st.text_input("Player Name (exact)", value="LeBron James")

with right:
    stat_choice = st.selectbox(
        "Bet Type",
        ["PRA", "Points", "Assists", "Rebounds", "3PT Made", "PR", "PA", "RA"],
        index=0,
    )
    bet_line = st.number_input("Betting Line", min_value=0.0, value=35.5, step=0.5)
    pick_side = st.radio("Pick", ["Over", "Under"], horizontal=True, index=0)
    is_favorite = st.toggle("⭐ Favorite this line", value=False, help="Mark this specific player/line as a favorite to enable post generation")

# Map UI choice to splits key (used throughout)
stat_key_map = {
    "PRA": "pra",
    "Points": "pts",
    "Assists": "ast",
    "Rebounds": "reb",
    "3PT Made": "fg3m",
    "PR": "pr",
    "PA": "pa",
    "RA": "ra",
}
key = stat_key_map[stat_choice]

player_id = get_player_id_by_name(player_name) if player_name else None
if player_id is None:
    st.warning("Enter an exact player name (e.g., LeBron James)")
else:
    st.subheader("3) Player Venue Splits")
    with st.spinner("Computing splits..."):
        splits = get_player_splits(player_id=player_id, season=season, season_type=season_type)
    col1, col2, col3 = st.columns(3)
    def fmt_section(section: str, container, metric_key: str, label: str):
        home = splits.get(section, {}).get("home", {})
        away = splits.get(section, {}).get("away", {})
        container.metric(f"Home {label}", f"{home.get(metric_key, 0):.1f}", help="Average at home")
        container.metric(f"Away {label}", f"{away.get(metric_key, 0):.1f}", help="Average on road")
        container.caption(f"Home games: {home.get('games', 0)} | Away games: {away.get('games', 0)}")
    with col1:
        st.markdown("**Season**")
        fmt_section("season", st, key, stat_choice)
    with col2:
        st.markdown("**Last 10**")
        fmt_section("last10", st, key, stat_choice)
    with col3:
        st.markdown("**Last 5**")
        fmt_section("last5", st, key, stat_choice)

    # Simple evaluation vs line using season split and venue from matchup/team selection
    venue = "Home" if team_side == "Home" else "Road"
    venue_key = "home" if venue == "Home" else "away"
    season_val = splits.get("season", {}).get(venue_key, {}).get(key) or 0.0
    delta = season_val - bet_line
    verdict = "Over" if delta >= 0 else "Under"
    st.info(f"Season {venue} {stat_choice}: {season_val:.1f} vs line {bet_line:.1f} → {verdict} ({delta:+.1f})")

    # Favorite -> Generate Post flow
    if is_favorite:
        st.markdown("---")
        st.subheader("Generate Professional Betting Post")
        gen_col1, gen_col2 = st.columns([1,3])
        with gen_col1:
            btn = st.button("Generate Post", type="primary")
        with gen_col2:
            regen_hint = st.text_input("Optional: Ask for a different angle (regenerate)", value="")

        if btn or st.session_state.get("last_generated_post"):
            with st.spinner("Generating post with OpenAI…"):
                try:
                    if btn:
                        content = generate_post_for_favorite(
                            player_name=player_name,
                            over_under=pick_side,
                            line_value=bet_line,
                            stat_label=stat_choice,
                            team_abbreviation=team_abbr,
                            opponent_abbreviation=opponent_abbr,
                            season=season,
                            season_type=season_type,
                            angle_hint=regen_hint.strip() or None,
                        )
                        st.session_state["last_generated_post"] = content
                    else:
                        content = st.session_state.get("last_generated_post", "")
                except Exception as e:
                    st.error(f"Failed to generate post: {e}")
                    content = ""

            if content:
                with st.expander("Preview Post", expanded=True):
                    st.text(content)

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.download_button(
                        label="Copy to Clipboard",
                        data=content,
                        file_name="favorite_nba_play.txt",
                        mime="text/plain",
                    )
                with c2:
                    # Build Twitter intent link
                    tweet = content
                    if len(tweet) > 275:
                        tweet = tweet[:272] + "…"
                    url = "https://twitter.com/intent/tweet?text=" + urllib.parse.quote(tweet)
                    st.link_button("Share on Twitter/X", url)
                with c3:
                    if st.button("Regenerate with new angle"):
                        try:
                            content2 = generate_post_for_favorite(
                                player_name=player_name,
                                over_under=pick_side,
                                line_value=bet_line,
                                stat_label=stat_choice,
                                team_abbreviation=team_abbr,
                                opponent_abbreviation=opponent_abbr,
                                season=season,
                                season_type=season_type,
                                angle_hint=regen_hint.strip() or "More matchup-driven, emphasize defensive ranks and pace.",
                            )
                            st.session_state["last_generated_post"] = content2
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to regenerate: {e}")

    st.subheader(f"5) Hit Rates vs Line — {stat_choice} (Home/Road)")
    # Build hit-rate table using full game log
    df_log = get_player_game_log(player_id=player_id, season=season, season_type=season_type)
    # Map stat key to column in game log
    col_map = {
        "pra": "PRA",
        "pts": "PTS",
        "ast": "AST",
        "reb": "REB",
        "fg3m": "FG3M",
        "pr": "PR",
        "pa": "PA",
        "ra": "RA",
    }
    col = col_map[key]

    def window_df(src: pd.DataFrame, n: Optional[int]) -> pd.DataFrame:
        return src if n is None else src.tail(n).copy()

    def summarize(src: pd.DataFrame) -> Tuple[int, float, float]:
        if src.empty:
            return 0, 0.0, 0.0
        vals = src[col].astype(float)
        games = int(len(vals))
        avg = float(vals.mean())
        over_pct = float((vals > bet_line).mean() * 100.0)
        return games, avg, over_pct

    def build_row(src: pd.DataFrame, label: str) -> dict:
        home = src[src["IS_HOME"]]
        away = src[~src["IS_HOME"]]
        hg, ha, hp = summarize(home)
        ag, aa, ap = summarize(away)
        return {
            "Window": label,
            "Home Games": hg,
            "Home Avg": round(ha, 1),
            "Home Over %": round(hp, 1),
            "Away Games": ag,
            "Away Avg": round(aa, 1),
            "Away Over %": round(ap, 1),
        }

    table_rows = []
    table_rows.append(build_row(window_df(df_log, None), "Season"))
    table_rows.append(build_row(window_df(df_log, 10), "Last 10"))
    table_rows.append(build_row(window_df(df_log, 5), "Last 5"))
    hit_table = pd.DataFrame(table_rows)
    hit_style = hit_table.style.format({
        "Home Avg": "{:.1f}",
        "Away Avg": "{:.1f}",
        "Home Over %": "{:.0f}%",
        "Away Over %": "{:.0f}%",
    })
    st.dataframe(hit_style, hide_index=True, width='stretch')
    st.caption("Over % = share of games above your line. Split by venue.")

st.subheader("4) Opponent Team Stats Allowed — Venue Specific")

# Identify opponent from selected matchup if available
opponent_abbr = None
if matchup:
    parts = matchup.split(" @ ")
    if len(parts) == 2:
        away, home = parts
        opponent_abbr = away if team_side == "Home" else home

def prepare_def_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    # Choose and rename key columns to show per-game opponent averages
    mapping = {
        "team_abbreviation": "Team",
        "OPP_FGA": "Opp FGA",
        "OPP_REB": "Opp REB",
        "OPP_AST": "Opp AST",
        "OPP_FG3A": "Opp 3PA",
        "PACE": "Pace",
    }
    # Accept alternative names
    keep = {"FGA": "Opp FGA", "REB": "Opp REB", "AST": "Opp AST", "FG3A": "Opp 3PA"}
    out = df.copy()
    for src, dst in mapping.items():
        if src in out.columns:
            out.rename(columns={src: dst}, inplace=True)
    for src, dst in keep.items():
        if src in out.columns:
            out.rename(columns={src: dst}, inplace=True)
    # No fallback/backfill: show Team as provided by API

    cols = [c for c in [
        "Team", "Opp FGA", "Opp REB", "Opp AST", "Opp 3PA", "Pace"] if c in out.columns]
    out = out[cols]
    # Annotate opponent row for clarity
    if opponent_abbr and "Team" in out.columns:
        out.loc[out["Team"] == opponent_abbr, "Team"] = out.loc[out["Team"] == opponent_abbr, "Team"] + " (Your Opponent)"
    return out

def style_def(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    sty = df.style.format({
        "Opp FGA": "{:.1f}",
        "Opp REB": "{:.1f}",
        "Opp AST": "{:.1f}",
        "Opp 3PA": "{:.1f}",
        "Pace": "{:.1f}",
    })
    if opponent_abbr:
        def highlight(row):
            color = "background-color: #fff3cd" if row.get("Team") == opponent_abbr else ""
            return [color] * len(row)
        sty = sty.apply(highlight, axis=1)
    return sty

colh, colr = st.columns(2)
with colh:
    st.markdown("**Opponent at Home (what they allow when playing at home)**")
    with st.spinner("Loading..."):
        home_def = get_opponent_defense_rankings("Home", season=season, season_type=season_type)
    htab = prepare_def_table(home_def).head(15)
    st.dataframe(style_def(htab), width='stretch', hide_index=True)
    st.caption("Per-game opponent averages by venue. Highlighted row is your selected opponent, if available.")
with colr:
    st.markdown("**Opponent on Road (what they allow when playing on the road)**")
    with st.spinner("Loading..."):
        road_def = get_opponent_defense_rankings("Road", season=season, season_type=season_type)
    rtab = prepare_def_table(road_def).head(15)
    st.dataframe(style_def(rtab), width='stretch', hide_index=True)
    st.caption("Per-game opponent averages by venue. Highlighted row is your selected opponent, if available.")


st.subheader("6) 📊 Dynamic Stat Analysis — Last 10 Games vs Opponent Rankings")

def _stat_key_and_column(choice: str) -> Tuple[str, str]:
	mapping = {
		"PTS": ("PTS", "PTS"),
		"REB": ("REB", "REB"),
		"AST": ("AST", "AST"),
		"FGA": ("FGA", "FGA"),
		"FG3A": ("FG3A", "FG3A"),
		"FTA": ("FTA", "FTA"),
	}
	return mapping.get(choice, ("PTS", "PTS"))

left2, right2 = st.columns(2)
with left2:
	# Prefer roster dropdown if team is known; fallback to free text
	roster_names = []
	dyn_player_name: Optional[str] = None
	dyn_player_id: Optional[int] = None
	if team_abbr:
		tid = get_team_id_by_abbreviation(team_abbr)
		if tid is not None:
			roster_df = get_team_roster(tid, season=season)
			if not roster_df.empty and "player" in roster_df.columns:
				roster_names = list(roster_df["player"].astype(str))
				default_index = 0
				if player_name in roster_names:
					default_index = roster_names.index(player_name)
				dyn_player_name = st.selectbox("Player (Dynamic Stat)", roster_names, index=default_index if roster_names else 0)
				if dyn_player_name:
					try:
						dyn_player_id = int(roster_df.loc[roster_df["player"] == dyn_player_name, "player_id"].iloc[0])
					except Exception:
						dyn_player_id = None
	if not roster_names:
		dyn_player_name = st.text_input("Player (Dynamic Stat)", value=player_name or "LeBron James")
		dyn_player_id = get_player_id_by_name(dyn_player_name) if dyn_player_name else None
with right2:
	dyn_stat_choice = st.selectbox("Stat", ["PTS", "REB", "AST", "FGA", "FG3A", "FTA"], index=0)

if dyn_player_id is None:
	st.info("Select a player (or enter a valid name) for dynamic analysis.")
else:
	opp_ranks = build_opponent_rankings_for_stat(dyn_stat_choice, season=season, season_type=season_type)
	dfp = get_player_game_log(player_id=dyn_player_id, season=season, season_type=season_type)
	last10 = dfp.tail(10).copy() if not dfp.empty else dfp

	stat_key, col_name = _stat_key_and_column(dyn_stat_choice)

	lines = [f"📊 {dyn_player_name} – {stat_key} vs Opponent Rankings", ""]
	# Iterate most recent first
	for _, row in last10[::-1].iterrows():
		matchup = row.get("MATCHUP", "")
		opp_abbr = get_opponent_abbreviation_from_matchup(matchup) or ""
		wl = str(row.get("WL", "")).strip()
		game_id = str(row.get("GAME_ID", "")).strip()
		team_from_matchup = None
		if isinstance(matchup, str) and matchup:
			parts = matchup.split(" ")
			if parts:
				team_from_matchup = parts[0]
		score = get_game_score(game_id, team_from_matchup or "", opp_abbr or "", season) if game_id and team_from_matchup and opp_abbr else None
		score_str = score or ""

		try:
			value = float(row.get(col_name, 0))
		except Exception:
			value = 0.0

		rank_display = "?"
		opp_avg = None
		if not opp_ranks.empty and opp_abbr:
			m = opp_ranks[opp_ranks["team_abbreviation"] == opp_abbr]
			if not m.empty:
				try:
					rank_display = str(int(m.iloc[0]["rank"]))
				except Exception:
					rank_display = "?"
				try:
					opp_avg = float(m.iloc[0]["value"])
				except Exception:
					opp_avg = None

		opp_name = get_team_name_by_abbreviation(opp_abbr or "") or (opp_abbr or "Unknown")
		opp_avg_str = f"{opp_avg:.1f}" if opp_avg is not None else "N/A"

		lines.append(f"vs {opp_abbr} ({wl} {score_str})")
		# Show integers for game-level boxscore stats
		try:
			lines.append(f"{stat_key}: {int(round(value))}")
		except Exception:
			lines.append(f"{stat_key}: {value}")
		lines.append(f"Opp: {opp_name} – #{rank_display} Opp {stat_key} ({opp_avg_str})")
		lines.append("")

	out_text = "\n".join(lines).strip()
	st.text(out_text)



st.subheader("7) 🧵 Generate Betting Analysis Thread")

left3, right3 = st.columns([3,1])
with left3:
	with st.spinner("Building thread from venue splits and opponent rankings..."):
		thread_text = generate_betting_thread(season=season, season_type=season_type)
	st.text(thread_text)
with right3:
	st.download_button(
		label="Copy as full thread",
		data=thread_text,
		file_name="nba_thread.txt",
		mime="text/plain",
	)

