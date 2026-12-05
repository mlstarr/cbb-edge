"""Stage-C adjustments found by leave-one-season-out testing on 2023-26 walk-forward residuals (small but consistent in 3 of 4 seasons):
  conference prior : early in a season, teams regress toward their CONFERENCE's strength (last season's mean margin of conference-mates), not the national mean
  transfer value   : incoming transfers' production at their previous school (game score above replacement, shrunk) weighted by their share of current minutes
  pace stretch     : the model compresses pace; totals run ~1 pt too high in slow games and too low in fast ones
Conference and transfer terms fade as games accumulate: exp(-games_played / tau)."""
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
REPL, PM = 7.0, 120.0

def team_features(G, IDX, T, season, asof, players_path="data/players.parquet"):
    """Return dict(cm, iv, gp): conference prior strength, incoming-transfer value, games played per team index as of `asof`."""
    gs = G[(G.season == season) & (G.conference_competition.astype(float) > 0)] if "conference_competition" in G else G.iloc[:0]
    A = sp.coo_matrix((np.ones(len(gs)), (gs.hi, gs.ai)), shape=(T, T)); _, lab = connected_components(A, directed=False)
    tm = pd.concat([pd.DataFrame(dict(t=G.hi, season=G.season, mg=G.team_score_h - G.team_score_a)), pd.DataFrame(dict(t=G.ai, season=G.season, mg=G.team_score_a - G.team_score_h))])
    prev = tm[tm.season == season - 1].groupby("t").mg.mean(); cm = np.zeros(T)
    for c, sz in pd.Series(lab).value_counts().items():
        if sz < 5: continue
        idx = np.where(lab == c)[0]; v = prev.reindex(idx).dropna()
        if len(v) >= 5: cm[idx] = v.mean()
    cur = G[(G.season == season) & (G.date < asof)]; gp = np.zeros(T)
    for col in ("hi", "ai"):
        c = cur[col].value_counts(); gp[c.index.values] += c.values
    pl = pd.read_parquet(players_path, columns=["season", "athlete_id", "team_id", "game_date", "minutes", "points", "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "assists", "steals", "blocks", "turnovers", "fouls"])
    pl = pl[pl.season.isin([season - 1, season])]
    for c in pl.columns[4:]: pl[c] = pd.to_numeric(pl[c], errors="coerce").fillna(0)
    pl["gs"] = pl.points + .4 * pl.field_goals_made - .7 * pl.field_goals_attempted - .4 * (pl.free_throws_attempted - pl.free_throws_made) + .7 * pl.offensive_rebounds + .3 * pl.defensive_rebounds + pl.steals + .7 * pl.assists + .7 * pl.blocks - .4 * pl.fouls - pl.turnovers
    pl["ti"] = pl.team_id.map(IDX); pl = pl.dropna(subset=["ti"]); pl["ti"] = pl.ti.astype(int); pl["game_date"] = pd.to_datetime(pl.game_date)
    last = pl[pl.season == season - 1].groupby("athlete_id").agg(m=("minutes", "sum"), g=("gs", "sum"))
    q = ((last.g + PM / 40 * REPL) / ((last.m + PM) / 40) - REPL).to_dict()
    lt = pl[pl.season == season - 1].groupby(["athlete_id", "ti"]).minutes.sum().reset_index().sort_values("minutes").groupby("athlete_id").tail(1).set_index("athlete_id").ti.to_dict()
    x = pl[(pl.season == season) & (pl.game_date < asof) & (pl.minutes > 0)]; iv = np.zeros(T)
    if len(x):
        xm = x.groupby(["ti", "athlete_id"]).minutes.sum().reset_index(); xm["share"] = xm.minutes / xm.ti.map(x.groupby("ti").minutes.sum())
        xm["prior_t"] = xm.athlete_id.map(lt).fillna(-1).astype(int); xm["q"] = xm.athlete_id.map(q).fillna(0.0)
        inc = xm[(xm.prior_t >= 0) & (xm.prior_t != xm.ti)]; v = (inc.share * inc.q).groupby(inc.ti).sum(); iv[v.index.values] = v.values
    return dict(cm=cm, iv=iv, gp=gp)

def adjustments(F, hi, ai, poss, p):
    """(margin adj, total adj) in points for arrays of games; positive margin = favours home."""
    dec = np.exp(-((F["gp"][hi] + F["gp"][ai]) / 2) / p.get("xtra_tau", 10.0))
    am = dec * (p.get("k_conf", 0.25) * (F["cm"][hi] - F["cm"][ai]) + p.get("k_tr", 1.2) * (F["iv"][hi] - F["iv"][ai]))
    at = p.get("k_pace", 0.15) * (np.asarray(poss, float) - p.get("pace_mean", 69.14))
    return am, at
