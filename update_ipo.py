
#!/usr/bin/env python3
"""
update_ipo.py  --  IPO Analysis auto-updater (Gemini + Google Search grounding)

Kya karta hai:
  1. Gemini (Google Search ke saath) se aaj ke live / upcoming / recent India IPOs ki list nikalta hai.
  2. Har IPO ke liye GMP, debt, financials, company details nikalta hai aur
     "Risky / Medium / Profitable" verdict banwata hai.
  3. Sab kuch data/ipos.json me save karta hai, jise index.html padhta hai.
  4. "Aaj last date kiski hai" -> closing_today list Python khud date se nikalta hai (AI pe depend nahi).

Run:
  export GEMINI_API_KEY="..."
  python update_ipo.py

Optional env vars:
  GEMINI_MODEL   (default: gemini-2.5-flash)
  MAX_IPOS       (default: 12)  -- ek run me max kitne IPOs analyze karne hain
  INCLUDE_SME    (default: 1)   -- 0 karo to sirf Mainboard
"""

import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from google import genai
from google.genai import types

IST = timezone(timedelta(hours=5, minutes=30))
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_IPOS = int(os.getenv("MAX_IPOS", "12"))
INCLUDE_SME = os.getenv("INCLUDE_SME", "1") == "1"
PAUSE_SECONDS = 4  # free-tier rate limit se bachne ke liye calls ke beech gap

OUT_FILE = Path(__file__).resolve().parent / "data" / "ipos.json"

VALID_VERDICTS = {"Risky", "Medium", "Profitable"}
VALID_STATUS = {"upcoming", "open", "closed", "listed"}


# --------------------------------------------------------------------------
# Gemini helpers
# --------------------------------------------------------------------------
def make_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        sys.exit("ERROR: GEMINI_API_KEY environment variable set nahi hai.")
    return genai.Client(api_key=key)


def ask_gemini(client: genai.Client, prompt: str, retries: int = 4):
    """Google Search grounding ke saath Gemini ko call karo.
    Returns (text, sources) -- sources = [{title, url}, ...]"""
    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        temperature=0.2,
    )
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=prompt, config=config
            )
            text = resp.text or ""
            if not text.strip():
                raise RuntimeError("Gemini ne khaali jawab diya")
            return text, extract_sources(resp)
        except Exception as e:  # noqa: BLE001 - network/quota/etc sab retry
            last_err = e
            wait = 5 * attempt * attempt
            print(f"  [warn] Gemini call fail (try {attempt}/{retries}): {e}. {wait}s ruk raha hoon...")
            time.sleep(wait)
    raise RuntimeError(f"Gemini call {retries} baar fail hui: {last_err}")


def extract_sources(resp) -> list:
    out, seen = [], set()
    try:
        meta = resp.candidates[0].grounding_metadata
        for ch in (meta.grounding_chunks or []):
            web = getattr(ch, "web", None)
            if web and web.uri and web.uri not in seen:
                seen.add(web.uri)
                out.append({"title": web.title or web.uri, "url": web.uri})
    except Exception:  # noqa: BLE001
        pass
    return out[:8]


def parse_json(text: str):
    """Model ke text me se pehla valid JSON object/array nikalo (```json fences handle karta hai)."""
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = dec.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("Response me valid JSON nahi mila")


# --------------------------------------------------------------------------
# Step 1: IPO list
# --------------------------------------------------------------------------
def fetch_ipo_list(client, today: date) -> list:
    sme_line = "Mainboard aur SME dono shamil karo." if INCLUDE_SME else "Sirf Mainboard IPOs lo, SME mat lo."
    prompt = f"""
Aaj ki date {today.isoformat()} hai (IST). Google Search se India ke IPOs ki latest list nikalo:
- jo abhi OPEN hain,
- jo agle 14 din me OPEN honge (upcoming),
- jo pichle 7 din me CLOSE ya LIST hue hain.
{sme_line}
Maximum {MAX_IPOS} IPOs. Mainboard ko priority do, phir jinki closing date sabse paas ho.

SIRF ek JSON array return karo (koi extra text nahi). Har item:
{{
  "name": "company ka naam",
  "segment": "Mainboard" ya "SME",
  "open_date": "YYYY-MM-DD" ya null,
  "close_date": "YYYY-MM-DD" ya null,
  "listing_date": "YYYY-MM-DD" ya null,
  "price_band": "e.g. 100-105" ya null,
  "status": "upcoming" | "open" | "closed" | "listed"
}}
Agar koi IPO ke baare me pakka nahi ho to usse mat daalo. Dates guess mat karo.
"""
    text, _ = ask_gemini(client, prompt)
    data = parse_json(text)
    if isinstance(data, dict):  # kabhi kabhi {"ipos":[...]} aata hai
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return [d for d in data if isinstance(d, dict) and d.get("name")]


# --------------------------------------------------------------------------
# Step 2: per-IPO analysis
# --------------------------------------------------------------------------
ANALYSIS_SCHEMA = """{
  "sector": "string",
  "about": "2 line me company kya karti hai (Hinglish)",
  "issue_size_cr": number | null,
  "fresh_issue_cr": number | null,
  "ofs_cr": number | null,
  "issue_price": number | null,
  "lot_size": number | null,
  "gmp_rupees": number | null,
  "gmp_percent": number | null,
  "gmp_as_of": "kab ka GMP data hai, e.g. 2026-12-10" | null,
  "expected_listing_price": number | null,
  "subscription_times": number | null,
  "revenue_cr": number | null,
  "pat_cr": number | null,
  "revenue_growth_percent": number | null,
  "total_debt_cr": number | null,
  "debt_to_equity": number | null,
  "roe_percent": number | null,
  "pe_ratio": number | null,
  "industry_pe": number | null,
  "promoter_holding_post_issue_percent": number | null,
  "use_of_proceeds": "short string (Hinglish)",
  "positives": ["max 4 short points (Hinglish)"],
  "risks": ["max 4 short points (Hinglish)"],
  "verdict": "Risky" | "Medium" | "Profitable",
  "verdict_reason": "2-3 line Hinglish me kyun yeh verdict (GMP, debt, profit, valuation ke numbers ke saath)",
  "confidence": "low" | "medium" | "high"
}"""

RUBRIC = """
Verdict rules (in sab ko saath me dekho, sirf GMP pe mat jao):
- "Profitable": company profit me hai, debt kam/manageable (D/E ~1 se neeche ya IPO fresh issue se debt chukayega),
  valuation peers jaisa ya sasta, aur GMP clearly positive (aam taur pe >10%) ya subscription strong.
- "Medium": mixed signals -- jaise GMP chhota positive/flat, ya debt thoda zyada, ya valuation mehenga par growth achhi,
  ya data adhoora.
- "Risky": loss-making ya profit gir raha, debt bahut zyada (D/E > 2 ya net worth se zyada), valuation bahut mehenga,
  GMP zero/negative, zyada OFS (promoters bech rahe), ya SME jahan liquidity/manipulation ka risk hai.
Agar important data (GMP ya financials) nahi mila to confidence "low" rakho aur verdict conservative (Medium ya Risky) do.
"""


def analyze_ipo(client, ipo: dict, today: date):
    prompt = f"""
Aaj ki date {today.isoformat()} hai. India ke IPO "{ipo['name']}" ({ipo.get('segment', '')}) ka Google Search se
latest data nikalo: GMP (grey market premium, ChittorGarh/IPOCentral/InvestorGain jaisi sites se), RHP/DRHP se
financials, total debt, valuation, subscription status, aur company details.

SIRF ek JSON object return karo (koi extra text nahi) is format me:
{ANALYSIS_SCHEMA}

Zaroori niyam:
- Jo data nahi mila uska value null rakho. Kabhi andaaza/guess ya invent mat karo.
- Sab amounts Rs crore me (jab tak field me rupees na likha ho).
- GMP ek unofficial indicator hai, guarantee nahi -- verdict_reason me ye ek line me yaad dilao.
{RUBRIC}
"""
    text, sources = ask_gemini(client, prompt)
    data = parse_json(text)
    if not isinstance(data, dict):
        raise ValueError("Analysis JSON object nahi tha")
    data["sources"] = sources
    return data


# --------------------------------------------------------------------------
# Cleaning / merging
# --------------------------------------------------------------------------
def to_date(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date() if s else None
    except (TypeError, ValueError):
        return None


def num(v):
    """'12.5', '12.5%', '₹1,200' jaise strings ko number me badlo; warna None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        m = re.search(r"-?\d[\d,]*\.?\d*", v.replace("₹", ""))
        if m:
            try:
                return float(m.group().replace(",", ""))
            except ValueError:
                return None
    return None


NUMERIC_FIELDS = [
    "issue_size_cr", "fresh_issue_cr", "ofs_cr", "issue_price", "lot_size",
    "gmp_rupees", "gmp_percent", "expected_listing_price", "subscription_times",
    "revenue_cr", "pat_cr", "revenue_growth_percent", "total_debt_cr",
    "debt_to_equity", "roe_percent", "pe_ratio", "industry_pe",
    "promoter_holding_post_issue_percent",
]


def clean_analysis(a: dict, issue_price_fallback=None) -> dict:
    for f in NUMERIC_FIELDS:
        a[f] = num(a.get(f))
    # GMP % khud nikal lo agar missing hai
    if a.get("gmp_percent") is None and a.get("gmp_rupees") is not None:
        price = a.get("issue_price") or issue_price_fallback
        if price:
            a["gmp_percent"] = round(a["gmp_rupees"] / price * 100, 1)
    v = str(a.get("verdict", "")).strip().capitalize()
    a["verdict"] = v if v in VALID_VERDICTS else "Medium"
    conf = str(a.get("confidence", "")).strip().lower()
    a["confidence"] = conf if conf in {"low", "medium", "high"} else "low"
    for k in ("positives", "risks"):
        a[k] = [str(x) for x in (a.get(k) or [])][:4]
    return a


def derive_status(ipo: dict, today: date) -> str:
    """Dates se status khud nikalo; model ke status pe poora bharosa nahi."""
    o, c, l = to_date(ipo.get("open_date")), to_date(ipo.get("close_date")), to_date(ipo.get("listing_date"))
    if l and today >= l:
        return "listed"
    if c and today > c:
        return "closed"
    if o and c and o <= today <= c:
        return "open"
    if o and today < o:
        return "upcoming"
    s = ipo.get("status")
    return s if s in VALID_STATUS else "upcoming"


def load_previous() -> dict:
    try:
        old = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        return {i["name"].lower(): i for i in old.get("ipos", [])}
    except Exception:  # noqa: BLE001
        return {}


def sort_key(ipo: dict):
    order = {"open": 0, "upcoming": 1, "closed": 2, "listed": 3}
    c = to_date(ipo.get("close_date")) or date.max
    return (order.get(ipo["status"], 9), c)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    now = datetime.now(IST)
    today = now.date()
    client = make_client()
    previous = load_previous()

    print(f"[{now:%Y-%m-%d %H:%M} IST] IPO list la raha hoon (model: {MODEL})...")
    try:
        listing = fetch_ipo_list(client, today)
    except Exception as e:  # noqa: BLE001
        if previous:
            print(f"[error] List nahi mili ({e}). Purana data hi rakh raha hoon.")
            return
        sys.exit(f"[error] List nahi mili aur purana data bhi nahi hai: {e}")

    listing = listing[:MAX_IPOS]
    print(f"  {len(listing)} IPOs mile.")

    results = []
    for n, ipo in enumerate(listing, 1):
        name = ipo["name"]
        ipo["status"] = derive_status(ipo, today)
        old = previous.get(name.lower())
        print(f"[{n}/{len(listing)}] {name} ({ipo['status']})")

        # Listed IPO ka analysis pehle se hai to dobara mat banao (API quota bachao)
        if ipo["status"] == "listed" and old and old.get("analysis"):
            ipo["analysis"] = old["analysis"]
            ipo["analysis_updated_at"] = old.get("analysis_updated_at")
        else:
            try:
                a = analyze_ipo(client, ipo, today)
                price = None
                m = re.findall(r"\d+\.?\d*", str(ipo.get("price_band") or ""))
                if m:
                    price = float(m[-1])  # upper band
                ipo["analysis"] = clean_analysis(a, price)
                ipo["analysis_updated_at"] = now.isoformat(timespec="minutes")
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] Analysis fail: {e}")
                if old and old.get("analysis"):
                    ipo["analysis"] = old["analysis"]
                    ipo["analysis_updated_at"] = old.get("analysis_updated_at")
                    ipo["stale"] = True
                else:
                    ipo["analysis"] = None
            time.sleep(PAUSE_SECONDS)

        c = to_date(ipo.get("close_date"))
        ipo["closes_today"] = bool(c and c == today and ipo["status"] == "open")
        ipo["days_left"] = (c - today).days if c and c >= today else None
        results.append(ipo)

    results.sort(key=sort_key)

    payload = {
        "updated_at": now.isoformat(timespec="minutes"),
        "today": today.isoformat(),
        "model": MODEL,
        "closing_today": [i["name"] for i in results if i["closes_today"]],
        "disclaimer": (
            "Yeh AI-generated analysis hai, sirf jaankari ke liye. GMP unofficial hota hai aur "
            "listing price ki guarantee nahi. Invest karne se pehle RHP padho ya SEBI-registered advisor se poochho."
        ),
        "ipos": results,
    }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. {len(results)} IPOs -> {OUT_FILE}")
    if payload["closing_today"]:
        print("Aaj last date:", ", ".join(payload["closing_today"]))


if __name__ == "__main__":
    main()
