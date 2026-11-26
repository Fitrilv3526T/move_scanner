#!/usr/bin/env python3
"""Move Scanner live engine. Runs on GitHub Actions every 15 min.
Scores the top USDT coins, writes docs/data/latest.json for the page, and paper-trades by itself:
every coin score is logged, and after 6 candles the scanner checks whether the big move and the promised
minimum up / down levels really happened (docs/data/signals-*.jsonl, outcomes-*.jsonl, track.json)."""
import os, sys, json, time, datetime
import numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "data"); MODEL = os.path.join(ROOT, "scanner", "model.json")
HOSTS = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com", "https://api2.binance.com"]
STABLE = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE", "USD1", "EUR", "EURI", "AEUR", "XUSD", "PAXG", "WBTC", "WBETH"}
NCOINS = int(os.environ.get("NCOINS", 40)); TFS = os.environ.get("TFS", "15m,1h").split(",")
IV_MIN = {"15m": 15, "1h": 60}
FEATS = ["trend", "rsi", "vol_z", "atr_exp", "rel6", "atr_rel90", "amihud_z", "spread_z", "dvol_shock", "taker_imb", "liq_rank"]

def get(path, params):
    last = None
    for h in HOSTS:
        try:
            r = requests.get(h + path, params=params, timeout=25)
            if r.status_code == 200: return r.json()
            last = r.status_code
        except Exception as e: last = e
        time.sleep(0.4)
    raise RuntimeError(f"{path} failed: {last}")

def universe(n):
    rows = [x for x in get("/api/v3/ticker/24hr", {}) if x["symbol"].endswith("USDT") and x["symbol"][:-4] not in STABLE]
    rows.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
    syms = [x["symbol"] for x in rows[:n]]
    return syms if "BTCUSDT" in syms else ["BTCUSDT"] + syms[:-1]

def klines(sym, iv, need):
    out = []; end = None
    while len(out) < need:
        p = {"symbol": sym, "interval": iv, "limit": 1000}
        if end: p["endTime"] = end
        k = get("/api/v3/klines", p)
        if not k: break
        out = k + out; end = k[0][0] - 1
        if len(k) < 1000: break
    return out[-need:]

def to_df(k, now_ms, mins):
    k = [r for r in k if r[6] < now_ms]                       # closed candles only
    if not k: return None
    d = pd.DataFrame(k).iloc[:, [0, 1, 2, 3, 4, 5, 7, 10]]
    d.columns = ["t", "o", "h", "l", "c", "v", "qv", "tb"]; d = d.astype(float)
    d.index = pd.to_datetime(d.t.astype("int64"), unit="ms"); d = d.drop(columns="t")
    return d.reindex(pd.date_range(d.index[0], d.index[-1], freq=f"{mins}min"))

def zs(x, w):
    mp = int(w * 0.8)
    return (x - x.rolling(w, min_periods=mp).mean()) / x.rolling(w, min_periods=mp).std()

def make_features(d, btc_r6, bpd):
    sm = bpd; N90 = 90 * bpd; Z = 60 * bpd; NV = 30 * bpd; FW = 6
    c, h, l, v = d.c, d.h, d.l, d.v
    qv = d.qv.replace(0, np.nan)
    F = pd.DataFrame(index=d.index)
    F["trend"] = c / c.rolling(200, min_periods=200).mean() - 1
    dl = c.diff()
    ag = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = (-dl).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["rsi"] = 100 - 100 / (1 + ag / al)
    F["vol_z"] = (v - v.rolling(20, min_periods=20).mean()) / v.rolling(20, min_periods=20).std()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr100 = tr.ewm(alpha=1 / 100, adjust=False, min_periods=100).mean()
    F["atr_exp"] = atr14 / atr100
    F["rel6"] = c.pct_change(FW) - btc_r6.reindex(d.index)
    F["atr_rel90"] = np.log(atr14 / atr14.rolling(N90, min_periods=int(N90 * 0.8)).mean())
    ami = c.pct_change().abs() / qv
    aml = np.log(ami.rolling(sm, min_periods=int(sm * 0.75)).mean().where(lambda x: x > 0))
    F["amihud_z"] = zs(aml, Z)
    k = 3 - 2 * np.sqrt(2)
    hl = np.log(h / l) ** 2; beta = hl + hl.shift()
    gamma = np.log(np.maximum(h, h.shift()) / np.minimum(l, l.shift())) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    spr = (2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).clip(lower=0)
    F["spread_z"] = zs(spr.rolling(sm, min_periods=int(sm * 0.75)).mean(), Z)
    dvs = qv.rolling(FW, min_periods=FW - 1).sum()
    F["dvol_shock"] = zs(np.log(dvs.where(dvs > 0)), Z)
    F["taker_imb"] = ((2 * d.tb - d.qv) / qv).rolling(FW, min_periods=FW - 1).mean()
    F["dvd"] = qv.rolling(NV, min_periods=int(NV * 0.8)).mean() * bpd
    F["atrp"] = atr14 / c
    F["hour"] = d.index.hour + d.index.minute / 60.0
    return F

def trailing_thr(x, W, N90, bpd, q=0.9):
    n = len(x); out = np.full(n, np.nan); a = x.values
    for i in range(N90 + W, n, bpd):
        seg = a[i - W - N90 + 1: i - W + 1]; seg = seg[np.isfinite(seg)]
        if len(seg) >= 0.8 * N90: out[i: i + bpd] = np.quantile(seg, q)
    return out


def live_thr(d, W, N90, q=0.9):
    c, h, l = d.c, d.h, d.l
    ue = h[::-1].rolling(W, min_periods=W).max()[::-1].shift(-1) / c - 1
    de = 1 - l[::-1].rolling(W, min_periods=W).min()[::-1].shift(-1) / c
    n = len(d); out = []
    for x in (ue, de):
        a = x.values[max(0, n - W - N90): n - W]; a = a[np.isfinite(a)]
        out.append(float(np.quantile(a, q)) if len(a) >= 0.8 * N90 else np.nan)
    return out

def jload(p, default):
    try: return json.load(open(p))
    except Exception: return default
def jsave(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f: json.dump(o, f, separators=(",", ":"))
    os.replace(p + ".tmp", p)

def scan_tf(iv, syms, M, now_ms):
    mins = M["mins"]; bpd = M["bpd"]; W = M["W"]; N90 = 90 * bpd; need = 92 * bpd + 10
    with ThreadPoolExecutor(8) as ex:
        raw = list(ex.map(lambda s: klines(s, iv, need), syms))
    grid = {s: to_df(k, now_ms, mins) for s, k in zip(syms, raw)}
    grid = {s: d for s, d in grid.items() if d is not None and len(d) > N90 // 2}
    btc = grid["BTCUSDT"]; btc_r6 = btc.c.pct_change(6)
    feats = {s: make_features(d, btc_r6, bpd) for s, d in grid.items()}
    liq = pd.Series({s: f["dvd"].iloc[-1] for s, f in feats.items()}).rank(pct=True)
    mu, sd, coef = np.array(M["mu"]), np.array(M["sd"]), np.array(M["coef"]); cut = M["cut"]; rows = []
    for s, d in grid.items():
        f = feats[s].iloc[-1].copy(); f["liq_rank"] = liq[s]
        x = f[FEATS].values.astype(float); thU, thD = live_thr(d, W, N90)
        if not np.isfinite(x).all() or not np.isfinite([thU, thD]).all() or f["atrp"] <= 0: continue
        p = float(1 / (1 + np.exp(-(np.clip((x - mu) / sd, -6, 6) @ coef + M["b"]))))
        b = int(np.searchsorted(M["edges"], p, side="right"))
        flag = "top1" if p >= cut["top1"] else "top3" if p >= cut["top3"] else "top5" if p >= cut["top5"] else None
        rows.append(dict(s=s, px=float(d.c.iloc[-1]), p=p, flag=flag, up=M["up80"][b] * thU * 100, dn=M["dn80"][b] * thD * 100,
                         up90=M["up90"][b] * thU * 100, dn90=M["dn90"][b] * thD * 100, tu=thU * 100, td=thD * 100))
    if not rows: raise RuntimeError(f"[{iv}] no coin could be scored")
    rows.sort(key=lambda r: -r["p"]); med = float(np.median([r["p"] for r in rows]))
    state = "quiet" if med < M["market"]["lo"] else "active" if med > M["market"]["hi"] else "normal"
    msg = {"quiet": "Few coins are unusually active.", "active": "Many coins are unusually active.", "normal": ""}[state]
    t_open = grid["BTCUSDT"].index[-1]
    return rows, state, msg, t_open, grid

def resolve(pending, grids, M_by_tf, counters, outf):
    keep = []; done = 0
    for sg in pending:
        g = grids.get(sg["tf"]); M = M_by_tf[sg["tf"]]; W = M["W"]
        if g is None or sg["s"] not in g: keep.append(sg); continue
        d = g[sg["s"]]; t = pd.Timestamp(sg["t"], unit="ms")
        if t not in d.index: continue                      # fell out of history window
        i = d.index.get_loc(t); fut = d.iloc[i + 1: i + 1 + W]
        if len(fut) < W:
            if len(d) - i - 1 < W * 3: keep.append(sg)
            continue
        if fut[["h", "l"]].isna().any().any(): continue
        c0 = d.c.iloc[i]; ue = (fut.h.max() / c0 - 1) * 100; de = (1 - fut.l.min() / c0) * 100
        big = int(ue >= sg["tu"] or de >= sg["td"]); ru8, rd8 = int(ue >= sg["u8"]), int(de >= sg["d8"])
        outf.write(json.dumps({"tf": sg["tf"], "t": sg["t"], "s": sg["s"], "big": big, "u": round(ue, 3), "d": round(de, 3), "ru8": ru8, "rd8": rd8,
                               "ru9": int(ue >= sg["u9"]), "rd9": int(de >= sg["d9"])}, separators=(",", ":")) + "\n")
        grp = ["all"] + [k for k, ok in (("f5", sg["fl"] in ("top1", "top3", "top5")), ("f3", sg["fl"] in ("top1", "top3")), ("f1", sg["fl"] == "top1")) if ok]
        for k in grp:
            c = counters.setdefault(sg["tf"], {}).setdefault(k, {"n": 0, "big": 0, "up": 0, "dn": 0})
            c["n"] += 1; c["big"] += big; c["up"] += ru8; c["dn"] += rd8
        done += 1
    return keep, done

def main():
    M = jload(MODEL, None)
    if not M: sys.exit("scanner/model.json missing. Run export_model.py in Colab and upload model.json to scanner/.")
    now = datetime.datetime.now(datetime.timezone.utc); now_ms = int(now.timestamp() * 1000)
    today = now.strftime("%Y-%m-%d"); state = jload(os.path.join(DATA, "state.json"), {"last": {}, "pending": [], "counters": {}, "since": today})
    syms = universe(NCOINS); out = {"updated": now.isoformat(), "tf": {}, "ref": {k: v["ref"] for k, v in M["tf"].items()}}
    grids = {}; Mtf = M["tf"]; new_sig = []
    for iv in TFS:
        rows, st, msg, t_open, g = scan_tf(iv, syms, Mtf[iv], now_ms); grids[iv] = g
        out["tf"][iv] = {"candle": t_open.isoformat(), "market": {"state": st, "msg": msg},
                         "coins": [{k: (round(v, 4) if k == "p" else round(v, 3) if isinstance(v, float) and k != "px" else v) for k, v in r.items() if k not in ("up90", "dn90", "tu", "td")} for r in rows]}
        tms = int(t_open.value // 10**6)
        if state["last"].get(iv) != tms:                       # log once per closed candle
            state["last"][iv] = tms
            for r in rows:
                new_sig.append({"tf": iv, "t": tms, "s": r["s"], "px": r["px"], "p": round(r["p"], 4), "fl": r["flag"], "u8": round(r["up"], 3), "d8": round(r["dn"], 3),
                                "u9": round(r["up90"], 3), "d9": round(r["dn90"], 3), "tu": round(r["tu"], 3), "td": round(r["td"], 3)})
        print(f"[{iv}] {len(rows)} coins, market {st}, flagged {sum(1 for r in rows if r['flag'])}, top: {', '.join(r['s'][:-4] + ' ' + format(r['p'], '.2f') for r in rows[:3])}")
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, f"outcomes-{today}.jsonl"), "a") as of:
        state["pending"], done = resolve(state["pending"], grids, Mtf, state["counters"], of)
    if new_sig:
        with open(os.path.join(DATA, f"signals-{today}.jsonl"), "a") as sf:
            for r in new_sig: sf.write(json.dumps(r, separators=(",", ":")) + "\n")
        state["pending"] += [dict(r, fl=r["fl"] or "") for r in new_sig]
    track = {"since": state["since"], "updated": now.isoformat(), "tf": {}}
    for iv, grp in state["counters"].items():
        c = grp.get("f3", {"n": 0, "big": 0, "up": 0, "dn": 0}); n = max(1, c["n"])
        track["tf"][iv] = {"n": c["n"], "big": round(100 * c["big"] / n), "up": round(100 * c["up"] / n), "dn": round(100 * c["dn"] / n),
                           "groups": {k: {"n": v["n"], "big": round(100 * v["big"] / max(1, v["n"]), 1), "up": round(100 * v["up"] / max(1, v["n"]), 1), "dn": round(100 * v["dn"] / max(1, v["n"]), 1)} for k, v in grp.items()}}
    jsave(os.path.join(DATA, "latest.json"), out); jsave(os.path.join(DATA, "track.json"), track); jsave(os.path.join(DATA, "state.json"), state)
    print(f"logged {len(new_sig)} scores, resolved {done} outcomes, pending {len(state['pending'])}")

if __name__ == "__main__":
    main()
