#!/usr/bin/env python3
"""
Trend Pullback 70 + Volume — бот уведомлений в Telegram.
Поддерживает несколько инструментов, и у каждой монеты — свой таймфрейм
(5m / 15m / 30m / 1h / 4h / 1d). Бары 5m/15m просматриваются окном (--scan),
чтобы сигналы не терялись между запусками GitHub.

Логика 1:1 с индикатором Pine:
  тренд: close > EMA200 и EMA200 > EMA200[slope_bars]
  вход:  RSI(14) пересекает уровень 40 снизу вверх
  объём: объём сигнальной свечи > объёма предыдущей (опц. + выше SMA20)
  SL = close - 2*ATR, TP = close + 1*ATR

Источники данных:
  kraken  — крипта (нативные 4H-свечи, без задержек): BTC-USD, ETH-USD, SOL-USD ...
  yahoo   — акции, фьючерсы, форекс, крипта: AAPL, ES=F, EURUSD=X, BTC-USD ...
  binance — USDT-пары без дефиса: GRTUSDT, DOGEUSDT, 1INCHUSDT (через data-api.binance.vision)

Таймфреймы: 5m, 15m, 30m, 1h, 4h, 1d.

Запуск:
  python3 tp70_bot.py --dry-run                 # проверка без отправки
  python3 tp70_bot.py --tf 1h,4h                # два таймфрейма за один прогон
  TELEGRAM_TOKEN=... TELEGRAM_CHAT_ID=... python3 tp70_bot.py
Конфиг — config.json рядом со скриптом. Таймфрейм можно задать общий
или свой для каждой монеты:

  {
    "source": "auto",
    "rsi_level": 40,
    "timeframes": ["1h", "4h"],                  // общий список по умолчанию
    "coins": [
      {"symbol": "BTC-USD", "timeframes": ["1h", "4h"]},
      {"symbol": "ETH-USD", "timeframes": ["15m"]},
      "SOL-USD",                                  // строка = общий timeframes
      "XRP-USD:15m,1h"                            // короткая запись
    ]
  }

ИСПРАВЛЕНИЯ в этой версии:
  1) время свечи в сообщении выводится в Europe/Kiev (совпадает с TradingView),
     а не в UTC;
  2) перед отправкой проверяется, не прошёл ли уже TP/SL от сигнальной свечи —
     устаревшие сигналы не отправляются;
  3) в .github/workflows/alerts.yml частота поднята до "*/1 * * * *".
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

# USDT-пары (GRTUSDT, 1INCHUSDT ...) — берём у Binance.
# api.binance.com отдаёт 451 с серверов GitHub (США), поэтому:
#   1) data-api.binance.vision — публичные данные Binance, доступны из США
#   2) api.mexc.com — резерв, если первый недоступен
BINANCE_HOSTS = ["https://data-api.binance.vision", "https://api.mexc.com"]
BINANCE_IV = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d"}
MEXC_IV = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "4h": "4h", "1d": "1d"}

KRAKEN_ALIAS = {"BTC": "XBT", "DOGE": "XDG"}
DEFAULT_COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD", "DOGE-USD"]

# --------------------------------- данные ---------------------------------
def kraken_pair(symbol):
    base, _, quote = symbol.replace("/", "-").upper().partition("-")
    base = KRAKEN_ALIAS.get(base, base)
    return base + quote


def fetch_kraken(symbol, tf):
    pair = kraken_pair(symbol)
    url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={KRAKEN_IV[tf]}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        js = json.loads(r.read())
    if js.get("error"):
        raise RuntimeError(f"kraken {pair}: {js['error']}")
    key = [k for k in js["result"] if k != "last"][0]
    rows = js["result"][key]
    df = pd.DataFrame([r[:7] for r in rows],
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
    if tf == "4h":                        # Yahoo не умеет 4H — собираем из 1H
        df = df.resample("4h", origin="epoch", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


def is_usdt_pair(symbol):
    """GRTUSDT / 1INCHUSDT — без дефиса, заканчивается на USDT."""
    s = symbol.upper().replace("/", "").replace("-", "")
    return s.endswith("USDT") and s.isalnum()


def fetch_binance(symbol, tf):
    """Свечи Binance (или MEXC как резерв). Возвращает (df, имя_источника)."""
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
        if is_usdt_pair(sym):
            src = "binance"          # GRTUSDT, DOGEUSDT ... -> Binance/MEXC
        elif sym.endswith("-USD"):
            src = "kraken"           # BTC-USD ... -> Kraken
        else:
            src = "yahoo"            # AAPL, ES=F, EURUSD=X -> Yahoo
    else:
        src = source
    if src in ("binance", "mexc"):
        df, src = fetch_binance(symbol, tf)
    elif src == "kraken":
        df = fetch_kraken(symbol, tf)
    else:
        df = fetch_yahoo(symbol, tf)
    # отбрасываем незакрытую свечу
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(hours=TF_HOURS[tf]) <= now]
    return df, src

# -------------------------------- индикаторы --------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma((-d).clip(lower=0), n)
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50)


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr.fillna(df["high"] - df["low"]), n)


def prepare(df, trend_len=200, vol_len=20):
    """Считает EMA/RSI/ATR/SMA объёма один раз для всего окна баров."""
    d = df.copy()
    d["ema"] = ema(d["close"], trend_len)
    d["rsi"] = rsi(d["close"], 14)
    d["atr"] = atr(d, 14)
    d["vsma"] = d["volume"].rolling(vol_len).mean()
    return d


def eval_bar(d, i, slope_bars=5, rsi_level=40.0, use_vol_sma=False):
    """Проверяет условия входа на баре i (по уже подготовленному d)."""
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


def is_stale(d, info):
    """Проверка «цена уже прошла TP или SL» с момента сигнальной свечи.

    Возвращает True, если после сигнальной свечи был пробит TP или SL,
    либо текущая цена уже вышла за эти уровни — такой сигнал отправлять поздно.
    """
    tp = info["entry"] + info["atr"]
    sl = info["entry"] - 2 * info["atr"]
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


def check(df, trend_len=200, slope_bars=5, rsi_level=40.0, use_vol_sma=False,
          vol_len=20, idx=None):
    """Проверка последнего закрытого бара (idx=None) или конкретного бара idx."""
    if len(df) < max(trend_len, slope_bars) + 10:
        return None
    d = prepare(df, trend_len, vol_len)
    i = len(d) - 1 if idx is None else idx
    if i < max(slope_bars, 1):
        return None
    return eval_bar(d, i, slope_bars=slope_bars, rsi_level=rsi_level, use_vol_sma=use_vol_sma)


def scan_bars(tf, scan):
    """Сколько последних баров просматривать.

    GitHub при каждом запуске (cron */1) проверяет окно в один час,
    чтобы не терять сигналы при задержке воркера. "auto" -> окно в один час.
    """
    if scan is None or str(scan).lower() == "auto":
        minutes = TF_HOURS[tf] * 60
        return max(1, int(round(60 / minutes)))
    try:
        return max(1, int(scan))
    except Exception:
        return 1


def fmt(x):
    if x is None:
        return "-"
    ax = abs(x)
    dec = 6 if ax < 0.01 else 4 if ax < 1 else 2 if ax < 1000 else 0
    return f"{x:,.{dec}f}"


def make_message(sym, tf, info):
    local = pd.Timestamp(info["bar_time"]).tz_convert(LOCAL_TZ)
    return "\n".join([
        f"PULLBACK BUY {sym} {tf.upper()}",
        "Вход: " + fmt(info["entry"]),
        "SL: " + fmt(info["sl"]) + "  (-2 ATR)",
        "TP: " + fmt(info["tp"]) + "  (+1 ATR)",
        "RSI: " + f"{info['rsi']:.1f}" + f"  (пересёк {info.get('rsi_level', 40):g} снизу вверх)",
        "ATR: " + fmt(info["atr"]),
        "Свеча: " + local.strftime("%d.%m %H:%M") + " (Киев)",
    ] + (["Объём: x" + f"{info['vol_ratio']:.2f}" + " от средней"] if info["vol_ratio"] else []))


def send_telegram(token, chat_id, text):
    url = "https://api.telegram.org/bot" + token + "/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text,
                                   "disable_web_page_preview": "true"}).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=20) as r:
        return json.loads(r.read()).get("ok", False)

# ---------------------------------- main ----------------------------------
def load_config(path):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception as e:
            print(f"config.json не прочитан ({e}) — беру значения по умолчанию")
    return {}


def build_plan(cfg, args):
    """Возвращает (plan, order): plan = [(tf, [symbols]), ...], order = список монет.

    Понимает три формата coins:
      "BTC-USD"                                 — монета с общими timeframes
      "XRP-USD:15m,1h"                          — короткая запись
      {"symbol": "ETH-USD", "timeframes": ["15m"]}
    """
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
    ap.add_argument("--tf", default=None, help="таймфреймы по умолчанию: 15m,30m,1h,4h,1d (у монеты в config.json может быть свой)")
    ap.add_argument("--source", default=None, choices=["auto", "binance", "kraken", "yahoo"])
    ap.add_argument("--rsi-level", type=float, default=None)
    ap.add_argument("--vol-sma", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--history", type=int, default=0)
    ap.add_argument("--scan", default="auto",
                    help="сколько последних баров проверять: auto (час назад) или число")
    ap.add_argument("--send-test", action="store_true",
                    help="отправить тестовое сообщение в Telegram и выйти")
    args = ap.parse_args()

    cfg = load_config(args.config)
    plan, symbols = build_plan(cfg, args)
    tfs = [tf for tf, _ in plan]
    source = args.source or cfg.get("source", "auto")
    rsi_level = args.rsi_level if args.rsi_level is not None else float(cfg.get("rsi_level", 40))
    use_vol_sma = args.vol_sma or bool(cfg.get("use_vol_sma", False))

    token = os.environ.get("TELEGRAM_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not args.dry_run and not (token and chat_id):
        print("Нужны TELEGRAM_TOKEN и TELEGRAM_CHAT_ID (или запусти с --dry-run)")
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

    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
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

                # сигналы ищем не только в последнем баре, а в окне
                # (при задержке GitHub 5m/15m бары могут накопиться)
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

                    # НОВОЕ: не шлём сигнал, если цена уже пробежала TP/SL
                    stale = is_stale(prep, info)
                    if stale:
                        print(f"{sym:10s} {tf}: сигнал устарел ({stale}), пропуск")
                        state[f"{sym}|{tf}"] = key
                        continue

                    msg = make_message(sym, tf, info)
                    print("=" * 55); print(msg)
                    if args.dry_run:
                        fired += 1
                    elif send_telegram(token, chat_id, msg):
                        state[f"{sym}|{tf}"] = key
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
        json.dump(state, open(STATE, "w"))
    print("-" * 55)
    print(f"монет: {len(symbols)} | таймфреймов: {len(tfs)} | проверок: {checked}"
          f" | сигналов: {fired} | ошибок: {len(errors)}")
    for e in errors:
        print("  !", e)


if __name__ == "__main__":
    main()
