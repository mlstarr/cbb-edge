"""Monthly, low-risk recalibration of the few global settings (margin_bias, tot_bias, margin_stretch, sigmas) from graded live predictions.
Team ratings already refresh every run; hyperparameters (half-lives, ridge strengths, etc.) stay fixed and are re-tuned by hand once a year.
Safeguards: only runs if >= MIN_DAYS since the last recalibration and >= MIN_N graded games since then; each move is shrunk toward the current
value (weight n/(n+K)) and capped. `python recalibrate.py --dry` prints the proposal without writing; `--force` ignores the schedule."""
import json, sys, numpy as np, pandas as pd
from results import load_graded
MIN_DAYS, MIN_N = 28, 300
K_BIAS, K_STRETCH, K_SIGMA = 600, 1500, 1000
CAP_MARGIN, CAP_TOTAL, CAP_STRETCH = 1.0, 2.0, 0.03
STRETCH_RANGE = (1.0, 1.15)

def main(argv):
    dry, force = "--dry" in argv, "--force" in argv
    P = json.load(open("data/params.json")); rc = P.get("recal", {}); last = pd.Timestamp(rc.get("last", "2000-01-01"))
    today = pd.Timestamp.now().normalize()
    if not force and (today - last).days < MIN_DAYS: print(f"recalibrate: last run {last.date()}, next after {(last + pd.Timedelta(days=MIN_DAYS)).date()}"); return
    d = load_graded()
    if d.empty: print("recalibrate: no graded games"); return
    d = d[pd.to_datetime(d.run) >= last] if "run" in d else d          # only predictions made under the current settings
    n = len(d)
    if n < MIN_N and not force: print(f"recalibrate: only {n} graded games since {last.date()} (need {MIN_N})"); return
    rm = (d.act_margin - d.model_margin); rt = (d.act_total - d.model_total)
    stretch, sm, st = P.get("margin_stretch", 1.0), P["sigma_margin"], P["sigma_total"]
    wb = n / (n + K_BIAS); ws = n / (n + K_STRETCH); wg = n / (n + K_SIGMA)
    # margin bias enters before the stretch, so convert the residual shift back to pre-stretch units
    dm = float(np.clip(wb * rm.mean() / stretch, -CAP_MARGIN, CAP_MARGIN)); dt = float(np.clip(wb * rt.mean(), -CAP_TOTAL, CAP_TOTAL))
    x = d.model_margin - d.model_margin.mean(); slope = float((x * (d.act_margin - d.act_margin.mean())).sum() / (x * x).sum())
    ds = float(np.clip(ws * (slope - 1.0), -CAP_STRETCH, CAP_STRETCH)); new_stretch = float(np.clip(stretch * (1 + ds), *STRETCH_RANGE))
    sm_new = (1 - wg) * sm + wg * float((rm - rm.mean()).std()); st_new = (1 - wg) * st + wg * float((rt - rt.mean()).std())
    new = dict(margin_bias=round(P["margin_bias"] + dm, 3), tot_bias=round(P["tot_bias"] + dt, 3), margin_stretch=round(new_stretch, 4),
               sigma_margin=round(sm_new, 2), sigma_total=round(st_new, 2))
    print(f"recalibrate: n={n} since {last.date()} | residual mean margin {rm.mean():+.2f} total {rt.mean():+.2f} | slope {slope:.3f}")
    for k, v in new.items(): print(f"  {k}: {P.get(k)} -> {v}")
    if dry: print("dry run: nothing written"); return
    hist = rc.get("history", []) + [dict(date=str(today.date()), n=int(n), resid_margin=round(float(rm.mean()), 2), resid_total=round(float(rt.mean()), 2), slope=round(slope, 3), **new)]
    P.update(new); P["recal"] = dict(last=str(today.date()), history=hist[-24:]); json.dump(P, open("data/params.json", "w"), indent=1)

if __name__ == "__main__": main(sys.argv[1:])
