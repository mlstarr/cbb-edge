"""Closing-line value (CLV) and line-movement report.
Open = first line we saw for a game, close = last line we saw before tip (3 snapshots/day, so 'close' is approximate).
CLV on a flagged play = how many points the market moved toward our side after we flagged it (positive = we beat the close).
Also tests whether big line moves tend to CONTINUE (follow) or REVERT (fade) against the final score. No ticket-% data exists in free feeds,
so 'public side' cannot be identified directly; this tests the move itself."""
import numpy as np, pandas as pd
SPREAD_EDGE, TOTAL_EDGE, WIN = 3.0, 4.0, 100 / 110
MOVE_S, MOVE_T, MAXMOVE = 1.5, 2.0, 10.0

def _rec(w, l):
    n = w + l; return dict(w=int(w), l=int(l), pct=round(w / n, 3) if n else None, units=round(w * WIN - l, 2))

def build(log="data/predictions_log.csv", hist="data/lines_history.csv", games="data/games.parquet"):
    h = pd.read_csv(hist, dtype={"game_id": str}); h["fetched"] = pd.to_datetime(h.fetched); h = h.sort_values("fetched")
    f = h.groupby("game_id").agg(n=("fetched", "size"), o_s=("spread_home", "first"), c_s=("spread_home", "last"), o_t=("total", "first"), c_t=("total", "last")).reset_index()
    L = pd.read_csv(log, dtype={"game_id": str}); L["run"] = pd.to_datetime(L.run); L = L.sort_values("run").groupby("game_id").tail(1)
    g = pd.read_parquet(games)[["game_id", "team_score_h", "team_score_a"]]; g["game_id"] = g.game_id.astype(str)
    d = f.merge(L[["game_id", "home", "away", "pts_h", "pts_a"]], on="game_id").merge(g, on="game_id")
    d["mm"] = d.pts_h - d.pts_a; d["mt"] = d.pts_h + d.pts_a; d["act_m"] = d.team_score_h - d.team_score_a; d["act_t"] = d.team_score_h + d.team_score_a
    return d[d.n > 1]

def report(d=None):
    d = build() if d is None else d
    if d is None or len(d) < 30: return None
    out = dict(n_games=int(len(d)))
    # --- CLV on flagged plays (edge measured against the OPEN line)
    es = d.mm + d.o_s; et = d.mt - d.o_t                      # >0: lean home / over
    fs = d[es.abs() >= SPREAD_EDGE].copy(); fs["side"] = np.sign(es[fs.index]); fs["clv"] = np.where(fs.side > 0, fs.o_s - fs.c_s, fs.c_s - fs.o_s)
    fs["res"] = np.sign(fs.side * (fs.act_m + fs.o_s)); ft = d[et.abs() >= TOTAL_EDGE].copy(); ft["side"] = np.sign(et[ft.index]); ft["clv"] = np.where(ft.side > 0, ft.c_t - ft.o_t, ft.o_t - ft.c_t)
    ft["res"] = np.sign(ft.side * (ft.act_t - ft.o_t))
    def clv(x):
        if len(x) == 0: return None
        return dict(n=int(len(x)), avg=round(float(x.clv.mean()), 2), beat=round(float((x.clv > 0).mean()), 3), lost=round(float((x.clv < 0).mean()), 3),
                    at_open=_rec((x.res > 0).sum(), (x.res < 0).sum()))
    out["spread"] = clv(fs); out["total"] = clv(ft)
    # with / against the move among flagged plays
    def split(x):
        r = {}
        for k, m in [("market moved toward us", x.clv > 0), ("no move", x.clv == 0), ("market moved against us", x.clv < 0)]:
            s = x[m]; r[k] = dict(n=int(len(s)), rec=_rec((s.res > 0).sum(), (s.res < 0).sum()))
        return r
    out["spread_split"] = split(fs) if len(fs) else None; out["total_split"] = split(ft) if len(ft) else None
    # --- do big moves continue or revert?  bet at the CLOSE: follow = side of the move, fade = opposite
    ms = d.c_s - d.o_s; mt = d.c_t - d.o_t
    def moves(move, thr, act_vs_close):
        m = d[(move.abs() >= thr) & (move.abs() <= MAXMOVE)]; mv = move[m.index]
        r = np.sign(mv) * np.sign(act_vs_close[m.index]); w, l = int((r > 0).sum()), int((r < 0).sum()); n = w + l
        z = (w - n / 2) / np.sqrt(n / 4) if n else 0.0
        return dict(n=int(len(m)), follow=_rec(w, l), fade=_rec(l, w), z=round(float(z), 2))
    # spread: home line moved up (less negative) = money on away; home covers closing if am + c_s > 0 ; follow-the-move bets the side the line moved TOWARD
    # line went up => market likes the AWAY side => follow = away covers => sign convention below flips
    out["moves_spread"] = moves(-ms, MOVE_S, d.act_m + d.c_s)
    out["moves_total"] = moves(mt, MOVE_T, d.act_t - d.c_t)
    sig = lambda z: abs(z) >= 2.0
    out["verdict"] = ("Large line moves show no reliable tendency to continue or revert yet (sample too small)." if not (sig(out["moves_spread"]["z"]) or sig(out["moves_total"]["z"]))
                      else "A statistically notable pattern appears in line moves; keep watching before acting on it.")
    out["note"] = ("Open = first line the job saw, close = last one before tip (3 snapshots a day, so approximate). CLV above 0 means the market later moved our way. "
                   "Free feeds carry no ticket/handle percentages, so the public side cannot be identified directly; this tests whether line moves themselves continue or revert.")
    return out

if __name__ == "__main__":
    import json; print(json.dumps(report(), indent=1))
