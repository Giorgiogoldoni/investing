import sys, json, os, time, glob, datetime as dt, urllib.request
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__)); from issuers import issuer
try:
    sys.path.insert(0, os.environ.get("CORE_SCRIPTS", "core/scripts")); import generate_charts as G
except Exception as e:
    G = None; print("MOTORE CORE NON DISPONIBILE", repr(e)[:100])
R = json.load(open("regole.json"))["soglie"]
def wil(s, n): return s.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
def nn(v):
    if v is None or pd.isna(v): return True
    try: return not np.isfinite(float(v))
    except (TypeError, ValueError): return False
def f(x, d=4):
    if nn(x): return None
    v = float(x)
    return round(v, d) if np.isfinite(v) else None

def clean_json(x):
    """Rende serializzabili i risultati senza alterare i segnali: NaN/inf diventano null."""
    if isinstance(x, dict): return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    return x
def vote(v, lo, hi): return None if nn(v) else "Compra" if v >= hi else "Vendi" if v <= lo else "Neutrale"
def sgn(v): return None if nn(v) else "Compra" if v > 0 else "Vendi" if v < 0 else "Neutrale"
def label(v, lo, hi): return None if nn(v) else "Ipervenduto" if v < lo else "Ipercomprato" if v > hi else None
def agg(votes):
    v = [x for x in votes if x]
    if not v: return None, None
    s = (v.count("Compra") - v.count("Vendi")) / len(v) * 100; lo, hi = R["aggregato"]
    return ("Compra Adesso" if s >= hi else "Compra" if s >= lo else "Vendi Adesso" if s <= -hi else "Vendi" if s <= -lo else "Neutrale"), round(s, 1)
def calc(d):
    if len(d) < 30: return None
    h, l, c = d.High, d.Low, d.Close; pc = c.shift(1); up = c.diff()
    rsi = 100 - 100 / (1 + wil(up.clip(lower=0), 14) / wil((-up).clip(lower=0), 14))
    k = (100 * (c - l.rolling(9).min()) / (h.rolling(9).max() - l.rolling(9).min())).rolling(6).mean()
    srsi = 100 * (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min())
    mac = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = mac.ewm(span=9, adjust=False).mean(); diff = mac - sig
    s = np.sign(diff.iloc[-40:]).replace(0, np.nan).ffill().dropna(); ch = s[s != s.shift(1)].index[1:]; cross = None
    if len(ch):
        n = len(s) - 1 - s.index.get_loc(ch[-1])
        cross = {"direzione": "rialzista" if s.loc[ch[-1]] > 0 else "ribassista", "barre_fa": int(n), "recente": bool(n <= R["macd_recente"])}
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1); atr = wil(tr, 14)
    pdm = h.diff().where((h.diff() > -l.diff()) & (h.diff() > 0), 0.0); mdm = (-l.diff()).where((-l.diff() > h.diff()) & (-l.diff() > 0), 0.0)
    pdi = 100 * wil(pdm, 14) / atr; mdi = 100 * wil(mdm, 14) / atr; adx = wil(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    tp = (h + l + c) / 3; cci = (tp - tp.rolling(14).mean()) / (0.015 * tp.rolling(14).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    roc = 100 * (c / c.shift(12) - 1)
    lo_ = pd.concat([l, pc], axis=1).min(axis=1); bp = c - lo_; t2 = pd.concat([h, pc], axis=1).max(axis=1) - lo_
    av = lambda n: bp.rolling(n).sum() / t2.rolling(n).sum(); uo = 100 * (4 * av(7) + 2 * av(14) + av(28)) / 7
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min())
    e13 = c.ewm(span=13, adjust=False).mean(); bull = h - e13; bear = l - e13
    el = "Neutrale"
    if e13.iloc[-1] > e13.iloc[-2] and bear.iloc[-1] < 0 and bear.iloc[-1] > bear.iloc[-2]: el = "Compra"
    elif e13.iloc[-1] < e13.iloc[-2] and bull.iloc[-1] > 0 and bull.iloc[-1] < bull.iloc[-2]: el = "Vendi"
    L = lambda x: x.iloc[-1]; ls = L(c)
    adx_v = None if nn(L(adx)) else ("Neutrale" if L(adx) <= R["adx"] else "Compra" if L(pdi) > L(mdi) else "Vendi")
    ind = [
     {"nome": "RSI(14)", "valore": f(L(rsi), 2), "azione": vote(L(rsi), *R["rsi"]), "nota": label(L(rsi), 30, 70)},
     {"nome": "STOCH(9,6)", "valore": f(L(k), 2), "azione": vote(L(k), *R["stoch"]), "nota": label(L(k), 20, 80)},
     {"nome": "STOCHRSI(14)", "valore": f(L(srsi), 2), "azione": vote(L(srsi), *R["stoch"]), "nota": label(L(srsi), 20, 80)},
     {"nome": "MACD(12,26,9)", "valore": f(L(mac)), "azione": sgn(L(diff)), "nota": None},
     {"nome": "ADX(14)", "valore": f(L(adx), 2), "azione": adx_v, "nota": None},
     {"nome": "CCI(14)", "valore": f(L(cci), 2), "azione": sgn(L(cci)), "nota": label(L(cci), -100, 100)},
     {"nome": "ROC(12)", "valore": f(L(roc), 3), "azione": sgn(L(roc)), "nota": None},
     {"nome": "Ultimate Oscillator", "valore": f(L(uo), 2), "azione": None if nn(L(uo)) else sgn(L(uo) - 50), "nota": label(L(uo), 30, 70)},
     {"nome": "Bull/Bear Power(13)", "valore": f(L(bull) + L(bear)), "azione": el, "nota": None},
     {"nome": "Williams %R(14)", "valore": f(L(wr), 2), "azione": None, "nota": label(L(wr), -80, -20)},
     {"nome": "ATR(14)", "valore": f(L(atr)), "azione": None, "nota": None}]
    ma = []
    for n in (5, 10, 20, 50, 100, 200):
        sm = c.rolling(n).mean().iloc[-1]; em = c.ewm(span=n, adjust=False, min_periods=n).mean().iloc[-1]
        ma.append({"periodo": n, "sma": f(sm, 3), "v_sma": None if nn(sm) else "Compra" if ls > sm else "Vendi",
                   "ema": f(em, 3), "v_ema": None if nn(em) else "Compra" if ls > em else "Vendi"})
    vi = [x["azione"] for x in ind]; vm = [m[q] for m in ma for q in ("v_sma", "v_ema")]
    (ri, si), (rm, sm_), (rt, st) = agg(vi), agg(vm), agg(vi + vm)
    return {"barre": len(d), "ultima": str(d.index[-1].date()), "riassunto": rt, "saldo": st, "ind_riassunto": ri, "ind_saldo": si,
            "ipercomprati": sum(i["nota"] == "Ipercomprato" for i in ind), "ipervenduti": sum(i["nota"] == "Ipervenduto" for i in ind), "ma_riassunto": rm, "ma_saldo": sm_, "indicatori": ind, "medie": ma,
            "macd": {"macd": f(L(mac)), "segnale": f(L(sig)), "istogramma": f(L(diff)), "incrocio": cross}}
def lv(p, h, l, c, r):  # [S3,S2,S1,P,R1,R2,R3] forma classica
    return [l - 2 * (h - p), p - r, 2 * p - h, p, 2 * p - l, p + r, h + 2 * (p - l)]
def pivots(d):
    o, h, l, c = d.Open.iloc[-1], d.High.iloc[-1], d.Low.iloc[-1], d.Close.iloc[-1]; p = (h + l + c) / 3; r = h - l; w = (h + l + 2 * c) / 4
    x = (h + 2 * l + c) if c < o else (2 * h + l + c) if c > o else (h + l + 2 * c)
    out = {"Classico": lv(p, h, l, c, r), "Fibonacci": [p - r, p - .618 * r, p - .382 * r, p, p + .382 * r, p + .618 * r, p + r],
           "Camarilla": [c - r * 1.1 / 4, c - r * 1.1 / 6, c - r * 1.1 / 12, p, c + r * 1.1 / 12, c + r * 1.1 / 6, c + r * 1.1 / 4],
           "Woodie": lv(w, h, l, c, r), "DeMark": [None, None, x / 2 - h, x / 4, x / 2 - l, None, None]}
    return {k: [f(v, 3) for v in vals] for k, vals in out.items()}
def loadU():
    try: return {i["ticker_yf"]: i for i in json.load(urllib.request.urlopen("https://raw.githubusercontent.com/Giorgiogoldoni/core/main/data/tickers_universe.json", timeout=30))["instruments"]}
    except Exception: return {}
def serie(d, n=300):
    c = d.Close; up = c.diff(); mac = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean(); sig = mac.ewm(span=9, adjust=False).mean()
    rsi = 100 - 100 / (1 + wil(up.clip(lower=0), 14) / wil((-up).clip(lower=0), 14)); r = lambda x: [f(v, 4) for v in x.iloc[-n:]]
    return {"t": [str(i.date()) for i in d.index[-n:]], "o": r(d.Open), "h": r(d.High), "l": r(d.Low), "c": r(c), "ma20": r(c.rolling(20).mean()), "ma50": r(c.rolling(50).mean()),
            "ma200": r(c.rolling(200).mean()), "macd": r(mac), "sig": r(sig), "hist": r(mac - sig), "rsi": r(rsi)}
def recent(t, d):
    now = dt.datetime.now(dt.timezone.utc); a = now.date() if now.hour >= 16 else now.date() - dt.timedelta(days=1)
    while a.weekday() > 4: a -= dt.timedelta(days=1)
    if d.index[-1].date() >= a: return d, True
    try:
        x = yf.download(t, period="1mo", interval="1d", auto_adjust=False, progress=False)
        if isinstance(x.columns, pd.MultiIndex): x.columns = x.columns.get_level_values(0)
        x = x.dropna(subset=["Close"]); x.index = pd.to_datetime(x.index).tz_localize(None)
        n = x[x.index > d.index[-1]][["Open", "High", "Low", "Close"]]
        if len(n): d = pd.concat([d[["Open", "High", "Low", "Close"]], n])
    except Exception as e: print("FALLBACK", t, e)
    ok = d.index[-1].date() >= a; print("OK-FALLBACK" if ok else "LAG", t, d.index[-1].date(), "attesa", a); return d, ok
def core_sig(d):
    """Segnale del motore di core (BUY1/BUY2/BUY3/EXIT/WATCH...) con la data da cui vale. Stesso codice di core, su 2 anni di barre."""
    if G is None or len(d) < 60: return None
    try:
        x = d.iloc[-504:]; r = lambda c: [round(float(v), 4) for v in x[c].values]; hi, lo, cl = r("High"), r("Low"), r("Close")
        ka = G.calc_kama(cl); _, sb = G.calc_sar_array(hi, lo); ao = G.calc_ao_array(hi, lo)
        seg = G.calc_segnale_array(cl, ka, G.calc_er_array(cl), G.calc_baffetti_array(hi, lo), G.calc_ao_improving_array(ao), sb,
                                   G.calc_cross_days_array(cl, ka), G.calc_mm_align_array(cl), G.calc_rsi_array(cl))
        if not seg or seg[-1] is None: return None
        i = len(seg) - 1
        while i > 0 and seg[i - 1] == seg[-1]: i -= 1
        return {"segnale": seg[-1], "dal": str(x.index[i].date()), "barre": len(seg) - 1 - i}
    except Exception as e: print("CORE_SIG", repr(e)[:80]); return None
def compra_dal(d, maxk, cambi=False):
    """Data da cui lo stato (saldo) e' almeno 'Compra' senza interruzioni; None se oggi non lo e'."""
    sg = R["aggregato"][0]; x = d.iloc[-500:]
    def st(k):
        c = calc(x.iloc[:len(x) - k] if k else x); return c["saldo"] if c else None
    s0 = st(0)
    if s0 is None or s0 < sg: return None
    S = [s0] + [st(k) for k in range(1, 61 if cambi else 2) if len(x) - k >= 30]; k = len(S)
    while k <= maxk and len(x) - k >= 30 and all(s is not None and s >= sg for s in S[:k]):
        S.append(st(k)); k += 1
    k = next((i for i, s in enumerate(S) if s is None or s < sg), len(S)); prima = k >= len(S) and k > maxk - 1
    i0 = len(x) - k; c = x.Close
    out = {"dal": str(x.index[i0].date()), "barre": k - 1, "prezzo": f(c.iloc[i0], 3), "rend": f((c.iloc[-1] / c.iloc[i0] - 1) * 100, 1), "prima": bool(prima)}
    if cambi: v = [s is not None and s >= sg for s in S[:61]]; out["cambi"] = sum(v[i] != v[i + 1] for i in range(len(v) - 1))
    return out
def tfs(d, a):
    out = {}
    for k, fr, mk in (("D", d, 120), ("W", d.resample("W-FRI").agg(a).dropna(), 52), ("M", d.resample("ME").agg(a).dropna(), 24)):
        c = calc(fr)
        if c: c["compra"] = compra_dal(fr, mk, k == "D")
        out[k] = c
    return out
def build(t, d, U, ok):
    last, prev, y = d.iloc[-1], d.iloc[-2], d.iloc[-252:]; a = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}; u = U.get(t, {})
    return {"ticker": t, "isin": u.get("isin"), "nome": u.get("name", t), "valuta": "EUR", "aggiornato": ok, "borsa": "Borsa Italiana" if t.endswith(".MI") else "Xetra",
            "generato": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "prezzo": f(last.Close, 3), "var": f(last.Close - prev.Close, 3), "var_pct": f((last.Close / prev.Close - 1) * 100, 2),
            "min_gg": f(last.Low, 3), "max_gg": f(last.High, 3), "min_52": f(y.Low.min(), 3), "max_52": f(y.High.max(), 3),
            "tf": tfs(d, a), "pivot": pivots(d), "core": core_sig(d)}
def riga(t, o, d, U):
    g = lambda k: o["tf"].get(k) or {}; sal = [g(k).get("saldo") for k in "DWM"]; v = [x for x in sal if x is not None]; u = U.get(t, {}); c = (g("D").get("macd") or {}).get("incrocio") or {}
    sc = round(sum(v) / len(v), 1) if sal[0] is not None and sal[1] is not None else None
    tu = (d.Volume * d.Close).tail(20).mean() if "Volume" in d else None
    return {"ticker": t, "isin": o["isin"], "nome": o["nome"], "borsa": o["borsa"], "issuer": issuer(o["nome"]), "leva": bool(u.get("is_leveraged")), "classe": u.get("asset_class"),
            "prezzo": o["prezzo"], "var_pct": o["var_pct"], "ultima": g("D").get("ultima"), "agg": o["aggiornato"], "D": [g("D").get("riassunto"), g("D").get("saldo")],
            "W": [g("W").get("riassunto"), g("W").get("saldo")], "M": [g("M").get("riassunto"), g("M").get("saldo")], "sc": sc, "estr": g("D").get("ipercomprati"),
            "mx": c.get("direzione") if c.get("recente") else None, "turn": None if tu is None or pd.isna(tu) or not np.isfinite(float(tu)) else int(tu), "cd": [(g(k).get("compra") or {}).get("dal") for k in "DWM"], "rd": (g("D").get("compra") or {}).get("rend"), "cam": (g("D").get("compra") or {}).get("cambi"), "sig": (o.get("core") or {}).get("segnale"), "sigdal": (o.get("core") or {}).get("dal"), "det": False}
def run(ts, tag, top=40):
    U = loadU(); camp = {x.strip() for x in open("campione.txt") if x.strip()} if os.path.exists("campione.txt") else set(); res = {}; fails = []
    for t in ts:
        try:
            d = yf.Ticker(t).history(period="10y", interval="1d", auto_adjust=False).dropna(subset=["Close"])
            if len(d) < 60: print("SKIP", t, len(d)); fails.append({"ticker": t, "motivo": f"storia insufficiente ({len(d)} barre)"}); continue
            d.index = d.index.tz_localize(None); d, ok = recent(t, d); o = build(t, d, U, ok); res[t] = (o, riga(t, o, d, U), d); print("OK", t)
        except Exception as e: print("ERR", t, repr(e)[:100]); fails.append({"ticker": t, "motivo": repr(e)[:120]})
        time.sleep(0.5)
    best = {t for t, _ in sorted(((t, v[1]["sc"]) for t, v in res.items() if v[1]["sc"] is not None), key=lambda x: -x[1])[:top]}
    os.makedirs("data/tech", exist_ok=True); os.makedirs("data/tech_parts", exist_ok=True); json.dump(fails, open(f"data/tech_parts/falliti_{tag}.json", "w"), ensure_ascii=False)
    for t, (o, r, d) in res.items():
        if t in best or t in camp:
            o["serie"] = serie(d); r["det"] = True
            json.dump(clean_json(o), open(f"data/tech/{t.replace('.', '_')}.json", "w"), ensure_ascii=False, allow_nan=False)
    json.dump(clean_json([v[1] for v in res.values()]), open(f"data/tech_parts/part_{tag}.json", "w"), ensure_ascii=False, allow_nan=False)
def merge():
    rows = [r for p in sorted(glob.glob("data/tech_parts/part_*.json")) for r in json.load(open(p))]
    if not rows: print("NESSUN DATO: indice non scritto"); sys.exit(1)
    os.makedirs("data/tech", exist_ok=True)
    json.dump([x for p in sorted(glob.glob("data/tech_parts/falliti_*.json")) for x in json.load(open(p))], open("data/tech/falliti.json", "w"), ensure_ascii=False)
    json.dump(clean_json({"generato": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "righe": rows}), open("data/tech/index.json", "w"), ensure_ascii=False, allow_nan=False); print("INDICE", len(rows))
if __name__ == "__main__":
    if "--merge" in sys.argv: merge(); sys.exit()
    a = sys.argv[1].strip() if len(sys.argv) > 1 else ""; sh = os.environ.get("SHARD", "")
    if a:
        if sh and sh.split("/")[0] != "0": sys.exit()
        run([x.strip() for x in a.split(",") if x.strip()], "manuale")
    elif sh:
        i, n = map(int, sh.split("/")); camp = {x.strip() for x in open("campione.txt") if x.strip()}
        run(sorted(set(loadU()) | camp)[i::n], str(i))
    else: run([x.strip() for x in open("campione.txt") if x.strip()], "campione")
