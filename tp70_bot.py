#!/usr/bin/env python3
"""
Trend Pullback 70 + Volume — бот уведомлений в Telegram.
Версия с расчётом плюсовой/минусовой сделки и комиссии биржи.

НОВОЕ относительно tp70_bot.py:
  1) время свечи в сообщении — Europe/Kiev (совпадает с TradingView);
  2) в сообщении о сигнале сразу указаны:
       TP → ПЛЮС +X.XX% и SL → МИНУС -Y.YY% (уже за вычетом комиссии);
  3) бот следит за открытыми сигналами в state.json и, когда срабатывает
     TP или SL, шлёт отдельное сообщение с РЕЗУЛЬТАТОМ сделки:
       ✅ ПЛЮС +X.XX%  или  ❌ МИНУС -Y.YY% (чисто после комиссии);
  4) перед отправкой отсекаются устаревшие сигналы (цена уже прошла TP/SL);
  5) комиссия задаётся в config.json: "fee_pct": 0.1  (0.1% на сторону = 0.2% туда-обратно);
  6) размер позиции и банк: "bank": 1000, "trade_size": 100 — в сообщениях
     прибыль/убыток в долларах с позиции, а также текущий баланс банка
     (ведётся в state.json и обновляется по итогам каждой закрытой сделки).

Логика индикаторов 1:1 с оригиналом:
  тренд: close > EMA200 и EMA200 > EMA200[slope_bars]
  вход:  RSI(14) пересекает уровень 40 снизу вверх
  объём: объём сигнальной свечи > объёма предыдущей (опц. + выше SMA20)
  SL = close - 2*ATR, TP = close + 1*ATR
"""
import argparse, json, os, sys, urllib.request, urllib.parse
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state.json")
CONFIG = os.path.join(HERE, "config.json")
LOCAL_TZ = ZoneInfo("Europe/Kiev")

KRAKEN_IV = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
YAHOO_IV = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "4h": "60m", "1d": "1d"}
TF_HOURS = {"5m": 5 / 60, "15m": 0.25, "30m": 0.5, "1h": 1, "4h": 4, "1d": 24}

BINANCE_HOSTS = ["https://data-api.binance.vision", "https://api.mexc.com"]
BINANCE_IV = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d"}
MEXC_IV = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "4h": "4h", "1d": "1d"}

KRAKEN_ALIAS = {"BTC": "XBT", "DOGE": "XDG"}
DEFAULT_COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD", "DOGE-USD"]

# --------------------------------- данные ---------------------------------
def kraken_pair(symbol):
    base, _, quote = symbol.replace("/", "-").upper().partition("-")
    return KRAKEN_ALIAS.get(base, base) + quote


def fetch_kraken(symbol, tf):
    pair = kraken_pair(symbol)
    url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={KRAKEN_IV[tf]}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        js = json.loads(r.read())
    if js.get("error"):
        raise RuntimeError(f"kraken {pair}: {js['error']}")
    key = [k for k in js["result"] if k != "last"][0]
    df = pd.DataFrame([r[:7] for r in js["result"][key]],
                      columns=["ts", "open", "high", "low", "close", "vwap", "volume"])
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.set_index("dt").sort_index()
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["open", "high", "low", "close", "volume"]]


def fetch_yahoo(symbol, tf):
    rng = {"15m": "30d", "30m": "60d", "1h": "90d", "4h": "90d", "1d": "2y"}[tf]
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?interval={YAHOO_IV[tf]}&range={rng}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        js = json.loads(r.read())
    res = js["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": res["timestamp"], "open": q["open"], "high": q["high"],
                       "low": q["low"], "close": q["close"], "volume": q.get("volume")})
    df["dt"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.dropna(subset=["close"]).set_index("dt").sort_index()
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df[["open", "high", "low", "close", "volume"]]
    if tf == "4h":
        df = df.resample("4h", origin="epoch", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


def is_usdt_pair(symbol):
    s = symbol.upper().replace("/", "").replace("-", "")
    return s.endswith("USDT") and s.isalnum()


def fetch_binance(symbol, tf):
    sym = symbol.upper().replace("/", "").replace("-", "")
    last_err = None
    for host in BINANCE_HOSTS:
        interval = (MEXC_IV if "mexc" in host else BINANCE_IV)[tf]
        url = f"{host}/api/v3/klines?symbol={sym}&interval={interval}&limit=1000"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rows = json.loads(r.read())
            if not rows:
                raise RuntimeError("пустой ответ")
            df = pd.DataFrame(rows)
            df = pd.DataFrame({
                "ts": pd.to_numeric(df[0]),
                "open": pd.to_numeric(df[1], errors="coerce"),
                "high": pd.to_numeric(df[2], errors="coerce"),
                "low": pd.to_numeric(df[3], errors="coerce"),
                "close": pd.to_numeric(df[4], errors="coerce"),
                "volume": pd.to_numeric(df[5], errors="coerce"),
            })
            df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = df.dropna(subset=["close"]).set_index("dt").sort_index()
            name = "binance" if "binance" in host else "mexc"
            return df[["open", "high", "low", "close", "volume"]], name
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"{sym}: нет данных ни с Binance, ни с MEXC ({last_err!r})")


def fetch(symbol, tf, source="auto"):
    sym = symbol.upper()
    if source == "auto":
        src = "binance" if is_usdt_pair(sym) else ("kraken" if sym.endswith("-USD") else "yahoo")
    else:
        src = source
    if src in ("binance", "mexc"):
        df, src = fetch_binance(symbol, tf)
    elif src == "kraken":
        df = fetch_kraken(symbol, tf)
    else:
        df = fetch_yahoo(symbol, tf)
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(hours=TF_HOURS[tf]) <= now], src

# -------------------------------- индикаторы --------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()

def rsi(close, n=14):
    d = close.diff()
    return (100 - 100 / (1 + rma(d.clip(lower=0), n) / rma((-d).clip(lower=0), n).replace(0, np.nan))).fillna(50)

def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr.fillna(df["high"] - df["low"]), n)

def prepare(df, trend_len=200, vol_len=20):
    d = df.copy()
    d["ema"] = ema(d["close"], trend_len)
    d["rsi"] = rsi(d["close"], 14)
    d["atr"] = atr(d, 14)
    d["vsma"] = d["volume"].rolling(vol_len).mean()
    return d

def eval_bar(d, i, slope_bars=5, rsi_level=40.0, use_vol_sma=False):
    c, e, a = d["close"].iloc[i], d["ema"].iloc[i], d["atr"].iloc[i]
    trend = c > e and e > d["ema"].iloc[i - slope_bars]
    cross = d["rsi"].iloc[i] > rsi_level and d["rsi"].iloc[i - 1] <= rsi_level
    v, vp, vs = d["volume"].iloc[i], d["volume"].iloc[i - 1], d["vsma"].iloc[i]
    vol_ok = (v > vp) or v == 0 or np.isnan(v) or np.isnan(vp)
    if use_vol_sma:
        vol_ok = vol_ok and ((v > vs) or np.isnan(v) or np.isnan(vs))

    info = dict(bar_time=d.index[i], close=float(c), rsi=float(d["rsi"].iloc[i]),
                atr=float(a) if not np.isnan(a) else None,
                vol_ratio=float(v / vs) if vs and not np.isnan(vs) and vs > 0 else None,
                trend=bool(trend), cross=bool(cross), vol_ok=bool(vol_ok),
                rsi_level=float(rsi_level))
    info["signal"] = bool(trend and cross and vol_ok and a and a > 0)
    if info["signal"]:
        info["entry"], info["sl"], info["tp"] = float(c), float(c - 2 * a), float(c + a)
    return info

def check(df, trend_len=200, slope_bars=5, rsi_level=40.0, use_vol_sma=False, vol_len=20, idx=None):
    if len(df) < max(trend_len, slope_bars) + 10:
        return None
    d = prepare(df, trend_len, vol_len)
    i = len(d) - 1 if idx is None else idx
    if i < max(slope_bars, 1):
        return None
    return eval_bar(d, i, slope_bars=slope_bars, rsi_level=rsi_level, use_vol_sma=use_vol_sma)

def scan_bars(tf, scan):
    if scan is None or str(scan).lower() == "auto":
        return max(1, int(round(60 / (TF_HOURS[tf] * 60))))
    try:
        return max(1, int(scan))
    except Exception:
        return 1

# ---------------------------- расчёт PnL -----------------------------------
def net_pct(entry, exit_p, fee_pct):
    """Чистый результат сделки в % с учётом комиссии на вход и выход."""
    return (exit_p / entry - 1) * 100 - 2 * fee_pct

def is_stale(d, info):
    tp, sl = info["entry"] + info["atr"], info["entry"] - 2 * info["atr"]
    future = d[d.index > info["bar_time"]]
    if len(future):
        if future["high"].max() >= tp:
            return "TP уже пробит"
        if future["low"].min() <= sl:
            return "SL уже пробит"
    live = float(d["close"].iloc[-1])
    if live >= tp:
        return "цена уже выше TP"
    if live <= sl:
        return "цена уже ниже SL"
    return None

def resolve_open_trades(d, state, fee_pct, sym, tf, dry_run, token, chat_id,
                        trade_size=100.0):
    """Проверяем открытые сделки по этой монете/таймфрейму и шлём результат."""
    opens = state.get("open", {})
    for key in list(opens.keys()):
        tr = opens[key]
        if tr.get("symbol") != sym or tr.get("tf") != tf:
            continue
        entry, sl, tp = float(tr["entry"]), float(tr["sl"]), float(tr["tp"])
        bar_time = pd.Timestamp(tr["bar_time"])
        future = d[d.index > bar_time]
        if len(future) == 0:
            continue

        hit_sl = future[future["low"] <= sl]
        hit_tp = future[future["high"] >= tp]
        # консервативно: если оба пробиты в одной свече — считаем SL
        exit_p, reason = None, None
        if len(hit_sl) and (len(hit_tp) == 0 or hit_sl.index[0] <= hit_tp.index[0]):
            exit_p, reason, when = sl, "SL", hit_sl.index[0]
        elif len(hit_tp):
            exit_p, reason, when = tp, "TP", hit_tp.index[0]

        # защита от бесконечного ожидания: 96 закрытых баров
        if exit_p is None and len(future) >= 96:
            exit_p, reason, when = float(future["close"].iloc[-1]), "по времени", future.index[-1]

        if exit_p is None:
            continue

        pnl = net_pct(entry, exit_p, fee_pct)
        pnl_usd = trade_size * pnl / 100.0
        state["bank"] = float(state.get("bank", 1000.0)) + pnl_usd
        local_sig = bar_time.tz_convert(LOCAL_TZ)
        local_out = pd.Timestamp(when).tz_convert(LOCAL_TZ)
        emoji = "✅ ПЛЮС" if pnl > 0 else ("❌ МИНУС" if pnl < 0 else "➖ НОЛЬ")
        msg = "\n".join([
            f"{emoji} {pnl:+.2f}% ({pnl_usd:+.2f}$ с позиции {trade_size:.0f}$)  |  {sym} {tf.upper()}",
            f"Вход: {fmt(entry)}  →  Выход: {fmt(exit_p)} ({reason})",
            f"Комиссия: {fee_pct:.2f}% × 2 = {2*fee_pct:.2f}% уже учтена",
            f"Банк: {state['bank']:.2f}$",
            f"Свеча сигнала: {local_sig:%d.%m %H:%M} (Киев)  →  закрытие: {local_out:%d.%m %H:%M} (Киев)",
        ])
        print("=" * 55); print(msg)
        if not dry_run:
            send_telegram(token, chat_id, msg)
        del opens[key]

# ------------------------------ форматирование -----------------------------
def fmt(x):
    if x is None:
        return "-"
    ax = abs(x)
    dec = 6 if ax < 0.01 else 4 if ax < 1 else 2 if ax < 1000 else 0
    return f"{x:,.{dec}f}"

def make_message(sym, tf, info, fee_pct, trade_size=100.0, bank=1000.0):
    local = pd.Timestamp(info["bar_time"]).tz_convert(LOCAL_TZ)
    tp_pnl = net_pct(info["entry"], info["tp"], fee_pct)
    sl_pnl = net_pct(info["entry"], info["sl"], fee_pct)
    tp_usd = trade_size * tp_pnl / 100.0
    sl_usd = trade_size * sl_pnl / 100.0
    share = trade_size / bank * 100 if bank else 0
    return "\n".join([
        f"PULLBACK BUY {sym} {tf.upper()}",
        f"Позиция: {trade_size:.0f}$ ({share:.0f}% от банка {bank:.0f}$)",
        f"Вход: {fmt(info['entry'])}",
        f"TP: {fmt(info['tp'])}  (+1 ATR)  →  ✅ ПЛЮС {tp_pnl:+.2f}% ({tp_usd:+.2f}$)",
        f"SL: {fmt(info['sl'])}  (-2 ATR)  →  ❌ МИНУС {sl_pnl:+.2f}% ({sl_usd:+.2f}$)",
        f"Комиссия биржи: {fee_pct:.2f}% × 2 = {2*fee_pct:.2f}% уже вычтена",
        f"RSI: {info['rsi']:.1f}  (пересёк {info.get('rsi_level', 40):g} снизу вверх)",
        f"ATR: {fmt(info['atr'])}",
        f"Свеча: {local.strftime('%d.%m %H:%M')} (Киев)",
    ] + (["Объём: x" + f"{info['vol_ratio']:.2f}" + " от средней"] if info["vol_ratio"] else []))

def send_telegram(token, chat_id, text):
    url = "https://api.telegram.org/bot" + token + "/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text,
                                   "disable_web_page_preview": "true"}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=20) as r:
        return json.loads(r.read()).get("ok", False)

# ---------------------------------- конфиг ---------------------------------
def load_config(path):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception as e:
            print(f"config.json не прочитан ({e}) — беру значения по умолчанию")
    return {}

def build_plan(cfg, args):
    default_tfs = [t.strip().lower() for t in
                   (args.tf or ",".join(cfg.get("timeframes", ["1h"]))).split(",") if t.strip()]
    raw = cfg.get("coins", DEFAULT_COINS)
    if args.symbols:
        raw = args.symbols
    if isinstance(raw, str):
        raw = [x for x in raw.split(",") if x.strip()]

    per, order = {}, []
    for item in raw:
        tfs = None
        if isinstance(item, dict):
            sym = str(item.get("symbol") or item.get("coin") or item.get("name") or "").strip().upper()
            tfv = item.get("timeframes") or item.get("tf")
            if tfv is not None:
                seq = [tfv] if isinstance(tfv, str) else list(tfv)
                tfs = [str(t).strip().lower() for t in seq if str(t).strip()]
        else:
            sym = str(item).strip().upper()
            if ":" in sym:
                sym, _, tail = sym.partition(":")
                tfs = [t.strip().lower() for t in tail.split(",") if t.strip()]
        sym = sym.strip()
        if not sym:
            continue
        if tfs is None:
            tfs = list(default_tfs)
        if sym not in per:
            per[sym] = []
            order.append(sym)
        for t in tfs:
            if t not in per[sym]:
                per[sym].append(t)

    plan, first = [], {}
    for sym in order:
        for t in per[sym]:
            if t not in first:
                first[t] = len(plan)
                plan.append((t, []))
            plan[first[t]][1].append(sym)
    return plan, order

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--symbols", default=None, help="через запятую, перебивает config")
    ap.add_argument("--tf", default=None)
    ap.add_argument("--source", default=None, choices=["auto", "binance", "kraken", "yahoo"])
    ap.add_argument("--rsi-level", type=float, default=None)
    ap.add_argument("--fee-pct", type=float, default=None, help="комиссия на одну сторону, % (по умолчанию 0.1)")
    ap.add_argument("--bank", type=float, default=None, help="размер банка, $ (по умолчанию 1000)")
    ap.add_argument("--trade-size", type=float, default=None, help="размер позиции на сделку, $ (по умолчанию 100)")
    ap.add_argument("--vol-sma", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--history", type=int, default=0)
    ap.add_argument("--scan", default="auto", help="auto (час назад) или число баров")
    ap.add_argument("--send-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    plan, symbols = build_plan(cfg, args)
    tfs = [tf for tf, _ in plan]
    source = args.source or cfg.get("source", "auto")
    rsi_level = args.rsi_level if args.rsi_level is not None else float(cfg.get("rsi_level", 40))
    fee_pct = args.fee_pct if args.fee_pct is not None else float(cfg.get("fee_pct", 0.1))
    bank = args.bank if args.bank is not None else float(cfg.get("bank", 1000))
    trade_size = args.trade_size if args.trade_size is not None else float(cfg.get("trade_size", 100))
    use_vol_sma = args.vol_sma or bool(cfg.get("use_vol_sma", False))

    token = os.environ.get("TELEGRAM_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not args.dry_run and not (token and chat_id):
        print("Нужны TELEGRAM_TOKEN и TELEGRAM_CHAT_ID (или --dry-run)")
        sys.exit(1)

    for t in tfs:
        if t not in TF_HOURS:
            print(f"неизвестный таймфрейм {t}, доступны: {', '.join(TF_HOURS)}")
            sys.exit(1)

    if args.send_test:
        if not (token and chat_id):
            print("Нужны TELEGRAM_TOKEN и TELEGRAM_CHAT_ID")
            sys.exit(1)
        ok = send_telegram(token, chat_id,
                           "ТЕСТ: связка GitHub Actions -> Telegram работает. "
                           "Сигнал придёт, когда совпадут условия индикатора.")
        print("тестовое сообщение отправлено:", ok)
        return

    try:
        state = json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}
        if not isinstance(state, dict):
            state = {}
    except (ValueError, OSError):
        state = {}
    if not isinstance(state.get("open"), dict):
        state["open"] = {}
    if not isinstance(state.get("bank"), (int, float)):
        state["bank"] = bank

    fired = checked = 0
    errors = []

    for tf, syms in plan:
        print(f"\n===== {tf.upper()} =====")
        for sym in syms:
            try:
                df, used = fetch(sym, tf, source)
                info = check(df, rsi_level=rsi_level, use_vol_sma=use_vol_sma)
                if info is None:
                    print(f"{sym:10s} мало данных ({used})")
                    continue
                checked += 1

                # 1) сначала закрываем уже открытые сделки и шлём результат
                resolve_open_trades(df, state, fee_pct, sym, tf, args.dry_run, token, chat_id,
                                    trade_size=trade_size)

                if args.history:
                    d = df.copy()
                    d["ema"] = ema(d["close"], 200); d["rsi"] = rsi(d["close"], 14); d["atr"] = atr(d, 14)
                    hits = 0
                    for j in range(max(6, len(d) - args.history), len(d)):
                        tr = d["close"].iloc[j] > d["ema"].iloc[j] and d["ema"].iloc[j] > d["ema"].iloc[j - 5]
                        cr = d["rsi"].iloc[j] > rsi_level and d["rsi"].iloc[j - 1] <= rsi_level
                        vo = d["volume"].iloc[j] > d["volume"].iloc[j - 1]
                        if tr and cr and vo:
                            hits += 1
                            print(f"  {sym:10s} {d.index[j]:%d.%m %H:%M}  close={fmt(d['close'].iloc[j])} "
                                  f"rsi={d['rsi'].iloc[j]:.1f}")
                    if not hits:
                        print(f"  {sym:10s} сигналов за {args.history} баров нет")
                    continue

                # 2) ищем новые сигналы в окне
                k = scan_bars(tf, args.scan)
                prep = prepare(df)
                hits = [eval_bar(prep, j, rsi_level=rsi_level, use_vol_sma=use_vol_sma)
                        for j in range(max(6, len(prep) - k), len(prep))]
                hits = [h for h in hits if h["signal"]]
                last_hit = hits[-1] if hits else None

                if last_hit:
                    if len(hits) > 1:
                        print(f"{sym:10s} {tf}: сигналов в окне: {len(hits)} — отправляю последний")
                    key = f"{sym}|{tf}|{last_hit['bar_time']}"
                    info = last_hit
                    if state.get(f"{sym}|{tf}") == key:
                        print(f"{sym:10s} {tf}: сигнал уже отправлен")
                        continue

                    stale = is_stale(prep, info)
                    if stale:
                        print(f"{sym:10s} {tf}: сигнал устарел ({stale}), пропуск")
                        state[f"{sym}|{tf}"] = key
                        continue

                    msg = make_message(sym, tf, info, fee_pct, trade_size=trade_size, bank=bank)
                    print("=" * 55); print(msg)
                    if args.dry_run:
                        fired += 1
                    elif send_telegram(token, chat_id, msg):
                        state[f"{sym}|{tf}"] = key
                        state["open"][key] = dict(
                            symbol=sym, tf=tf, bar_time=str(info["bar_time"]),
                            entry=info["entry"], sl=info["sl"], tp=info["tp"],
                            fee_pct=fee_pct)
                        fired += 1
                        print("-> отправлено в Telegram")
                    else:
                        errors.append(f"{sym}/{tf}: telegram error")
                else:
                    why = []
                    if not info["trend"]:
                        why.append("нет тренда")
                    if not info["cross"]:
                        why.append(f"RSI не пересёк {rsi_level:g}")
                    if not info["vol_ok"]:
                        why.append("объём не растёт")
                    print(f"{sym:10s} нет сигнала ({', '.join(why)})  "
                          f"close={fmt(info['close'])} rsi={info['rsi']:.1f}  [{used}]")
            except Exception as e:
                errors.append(f"{sym}/{tf}: {e!r}")
                print(f"{sym:10s} ошибка: {e!r}")

    if not args.dry_run:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
    print("-" * 55)
    print(f"монет: {len(symbols)} | таймфреймов: {len(tfs)} | проверок: {checked}"
          f" | сигналов: {fired} | ошибок: {len(errors)}")
    for e in errors:
        print("  !", e)


if __name__ == "__main__":
    main()
