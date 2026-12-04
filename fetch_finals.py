"""Final scores from ESPN's public scoreboard for the last few days, so the Results tab can grade games before the hoopR data repo
(which publishes with a lag of about a day) has them. Writes data/finals.csv. Best effort; hoopR scores win when both exist."""
import requests, pandas as pd, datetime as dt
BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
rows = []
for i in range(0, 4):
    day = (dt.date.today() - dt.timedelta(days=i)).strftime("%Y%m%d")
    try:
        r = requests.get(f"{BASE}/scoreboard", params={"dates": day, "groups": 50, "limit": 400}, timeout=30); r.raise_for_status()
    except Exception as e: print("finals", day, "failed:", e); continue
    for ev in r.json().get("events", []):
        c = ev["competitions"][0]
        if not ev.get("status", {}).get("type", {}).get("completed"): continue
        try:
            h = next(x for x in c["competitors"] if x["homeAway"] == "home"); a = next(x for x in c["competitors"] if x["homeAway"] == "away")
            rows.append(dict(game_id=str(ev["id"]), team_score_h=int(h["score"]), team_score_a=int(a["score"])))
        except Exception: continue
old = pd.read_csv("data/finals.csv", dtype={"game_id": str}) if __import__("os").path.exists("data/finals.csv") else pd.DataFrame(columns=["game_id", "team_score_h", "team_score_a"])
df = pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("game_id", keep="last"); df.to_csv("data/finals.csv", index=False); print(len(rows), "final scores fetched;", len(df), "stored")
