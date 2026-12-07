"""
dynamic_scraper.py  --  REQUIRED WEB SCRAPING (1 interactive data source)
=======================================================================
Bangkok CCTV Traffic & Rain Dashboard

ROLE IN THE PROJECT
-------------------
Collects the WEATHER side of the story: half-hourly observations (temperature,
humidity, wind, pressure, precipitation, sky condition) for Bangkok on the
days the CCTV images were taken, so that rain can be compared with congestion.

    dates of data/cctv_clean.csv ──► Playwright (headless browser)
                                       │  open the station's history page,
                                       │  pick the date in the date picker,
                                       │  press "View", wait for the table
                                       ▼
                             data/weather.csv ──► predictive_engine.py

WHY A REAL BROWSER
------------------
Weather Underground's history page is a JavaScript application: the initial
HTML has no observations, the table is filled in after the page's scripts
have fetched the data. `requests` + BeautifulSoup therefore sees an empty
page, while Playwright can wait for the rendered rows and use the date picker.

WHY NOT RIDE-HAILING PRICES
---------------------------
The first idea for this project was to scrape Grab fares. Fare quotes need a
logged-in account and past prices cannot be collected after the fact, so no
real price data exists for 25-31 Aug 2026. Weather history is public and
covers exactly those dates.

STATIONS
--------
Two airport stations bracket the city: Don Mueang (VTBD, north) and
Suvarnabhumi (VTBS, east). Rain in Bangkok is often local, so both are
scraped and the engine treats "rain at either station" as rain over the city.

USAGE
-----
    pip install playwright
    playwright install chromium        # optional: Edge or Chrome is used if this is skipped
    python dynamic_scraper.py                       # dates taken from data/cctv_clean.csv
    python dynamic_scraper.py --start 2026-08-25 --end 2026-08-31 --headed

Be polite: one page per station per day (14 pages for this dataset), a random
pause between pages, and finished days are cached in data/weather_raw.csv.
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from data_engineering import CCTV_CLEAN_CSV, DATA_DIR

logger = logging.getLogger("dynamic_scraper")

WEATHER_CSV = DATA_DIR / "weather.csv"
WEATHER_RAW_CSV = DATA_DIR / "weather_raw.csv"      # text exactly as shown on the page
WEATHER_COLUMNS = ["timestamp", "station", "temp_c", "dew_point_c", "humidity_pct", "wind_dir",
                   "wind_kmh", "gust_kmh", "pressure_hpa", "precip_mm", "condition",
                   "is_rain", "rain_intensity", "source"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ScraperConfig:
    """Everything site-specific lives here so the scraping logic stays generic."""

    url_template: str = ("https://www.wunderground.com/history/daily/th/bangkok/"
                         "{station}/date/{year}-{month}-{day}")
    stations: dict = field(default_factory=lambda: {
        "VTBD": "Don Mueang Airport", "VTBS": "Suvarnabhumi Airport"})

    # CSS selectors, verified against the live page on 14 Nov 2026.
    selectors: dict = field(default_factory=lambda: {
        "table": "table.observations-table",
        "header": "table.observations-table thead th",
        "rows": "table.observations-table tbody tr",
        "date_selects": "select",                                   # month, day, year
        "view_button": "input[type='submit'][value='View'], button:has-text('View')",
        "consent": "button:has-text('Reject'), button:has-text('Decline')",   # optional banner
    })

    headless: bool = True
    # None = Playwright's own Chromium; if that is not installed the scraper
    # falls back to the Edge / Chrome already on the computer.
    browser_channel: Optional[str] = None
    nav_timeout_ms: int = 60_000      # page navigation
    dom_timeout_ms: int = 45_000      # waiting for the JavaScript-rendered table
    max_retries: int = 3              # attempts per station-day
    backoff_base_s: float = 3.0       # exponential backoff: 3 s, 6 s, 12 s
    polite_delay_s: tuple = (2.0, 5.0)  # random pause between pages
    screenshot_dir: Optional[Path] = DATA_DIR / "scrape_errors"


# ---------------------------------------------------------------------------
# Parsing helpers (pure functions -> easy to unit-test)
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_RAIN_RE = re.compile(r"rain|drizzle|shower|thunder|t-storm|storm", re.I)


def parse_measure(text: Optional[str]) -> tuple[float, str]:
    """'29 °C' -> (29.0, '°C') ; '0.3 in' -> (0.3, 'in') ; '-' -> (nan, '')."""
    if not text:
        return (np.nan, "")
    m = _NUM_RE.search(text)
    if not m:
        return (np.nan, "")
    return (float(m.group()), text[m.end():].strip().lower())


def to_celsius(text: Optional[str]) -> float:
    value, unit = parse_measure(text)
    return round((value - 32) * 5 / 9, 1) if "f" in unit else value


def to_kmh(text: Optional[str]) -> float:
    value, unit = parse_measure(text)
    return round(value * 1.609, 1) if "mph" in unit else value


def to_hpa(text: Optional[str]) -> float:
    value, unit = parse_measure(text)
    return round(value * 33.8639, 1) if unit.startswith("in") else value


def to_mm(text: Optional[str]) -> float:
    value, unit = parse_measure(text)
    return round(value * 25.4, 1) if unit.startswith("in") else value


def rain_intensity(condition: Optional[str]) -> int:
    """Sky-condition text -> 0 dry, 1 light rain / drizzle, 2 rain, 3 heavy rain / thunderstorm."""
    text = str(condition or "")
    if not _RAIN_RE.search(text):
        return 0
    if re.search(r"heavy|thunder|t-storm|storm", text, re.I):
        return 3
    if re.search(r"light|drizzle", text, re.I):
        return 1
    return 2


def structure_observations(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the scraped text table into typed, analysis-ready columns."""
    if raw.empty:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    out = pd.DataFrame({
        # Page times are station-local, i.e. Bangkok time -> same clock as the CCTV file names.
        "timestamp": pd.to_datetime(raw["date"] + " " + raw["time"], format="%Y-%m-%d %I:%M %p",
                                    errors="coerce"),
        "station": raw["station"],
        "temp_c": raw["temperature"].map(to_celsius),
        "dew_point_c": raw["dew_point"].map(to_celsius),
        "humidity_pct": raw["humidity"].map(lambda t: parse_measure(t)[0]),
        "wind_dir": raw["wind"].where(raw["wind"].str.fullmatch(r"[A-Z]{1,4}"), None),
        "wind_kmh": raw["wind_speed"].map(to_kmh),
        "gust_kmh": raw["wind_gust"].map(to_kmh),
        "pressure_hpa": raw["pressure"].map(to_hpa),
        "precip_mm": raw["precip"].map(to_mm),
        "condition": raw["condition"].str.strip(),
        "source": raw["source"],
    })
    out["rain_intensity"] = out["condition"].map(rain_intensity)
    # Rain = the observer reported it OR the gauge measured some.
    out["is_rain"] = (out["rain_intensity"] > 0) | (out["precip_mm"].fillna(0) > 0)
    out.loc[out["is_rain"] & (out["rain_intensity"] == 0), "rain_intensity"] = 1
    out = (out.dropna(subset=["timestamp"]).drop_duplicates(["station", "timestamp"])
           .sort_values(["station", "timestamp"]).reset_index(drop=True))
    return out[WEATHER_COLUMNS]


# ---------------------------------------------------------------------------
# Live Playwright scraper
# ---------------------------------------------------------------------------
_RAW_KEYS = ["time", "temperature", "dew_point", "humidity", "wind", "wind_speed",
             "wind_gust", "pressure", "precip", "condition"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


class WeatherScraper:
    """Drives a headless browser through the station's weather-history page.

    Use as a context manager so the browser is always closed:

        with WeatherScraper(cfg) as scraper:
            raw = scraper.scrape_range("VTBD", date(2026, 8, 25), date(2026, 8, 31))
    """

    def __init__(self, config: Optional[ScraperConfig] = None):
        self.cfg = config or ScraperConfig()
        self._pw = self._browser = self._context = self._page = None
        self.method_log: list[str] = []      # how each page was reached (date picker / url)

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self) -> "WeatherScraper":
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        channels = [self.cfg.browser_channel] if self.cfg.browser_channel else [None, "msedge", "chrome"]
        last = None
        for channel in channels:
            try:
                self._browser = self._pw.chromium.launch(headless=self.cfg.headless, channel=channel)
                logger.info("Browser: %s", channel or "Playwright Chromium")
                break
            except Exception as exc:          # that browser is not installed
                last = exc
        if self._browser is None:
            self._pw.stop()
            raise RuntimeError(f"No usable browser. Run `playwright install chromium`. ({last})")
        self._context = self._browser.new_context(locale="en-US", timezone_id="Asia/Bangkok",
                                                  viewport={"width": 1366, "height": 900})
        self._context.set_default_timeout(self.cfg.dom_timeout_ms)
        self._context.set_default_navigation_timeout(self.cfg.nav_timeout_ms)
        self._page = self._context.new_page()
        return self

    def __exit__(self, *exc) -> None:
        for closer in (self._context, self._browser):
            try:
                if closer:
                    closer.close()
            except Exception:  # browser may already be gone
                pass
        if self._pw:
            self._pw.stop()

    # -- page interactions --------------------------------------------------
    def _url(self, station: str, day: date) -> str:
        return self.cfg.url_template.format(station=station, year=day.year, month=day.month, day=day.day)

    def _wait_for_table(self) -> None:
        """The table is injected by JavaScript -> explicit wait for its first row."""
        self._page.locator(self.cfg.selectors["rows"]).first.wait_for(state="visible")

    def _open(self, station: str, day: date) -> None:
        """Load a station-day directly by URL."""
        page, sel = self._page, self.cfg.selectors
        page.goto(self._url(station, day), wait_until="domcontentloaded")
        try:                                   # optional consent banner: decline it
            page.locator(sel["consent"]).first.click(timeout=2_000)
        except Exception:
            pass
        self._wait_for_table()

    def _pick_date(self, station: str, day: date) -> None:
        """Change the day with the page's own date picker (month / day / year
        drop-downs + the View button) and wait for the table to be re-rendered."""
        page, sel = self._page, self.cfg.selectors
        selects = page.locator(sel["date_selects"])
        found = set()
        for i in range(selects.count()):
            box = selects.nth(i)
            labels = [t.strip() for t in box.locator("option").all_inner_texts()]
            if "August" in labels:
                box.select_option(label=_MONTHS[day.month - 1]); found.add("month")
            elif "31" in labels and "1" in labels:
                box.select_option(label=str(day.day)); found.add("day")
            elif str(day.year) in labels:
                box.select_option(label=str(day.year)); found.add("year")
        if found != {"month", "day", "year"}:
            raise ValueError(f"date picker not recognised (found {sorted(found)})")
        # Tag the rows now on screen; they disappear when the new day is drawn.
        page.locator(sel["rows"]).first.evaluate("row => row.setAttribute('data-stale', '1')")
        page.locator(sel["view_button"]).first.click()
        page.wait_for_url(f"**/{station}/date/{day.year}-{day.month}-{day.day}")
        page.locator(sel["rows"] + ":first-child:not([data-stale])").wait_for(state="visible")

    def _read_table(self) -> list[dict]:
        """Read every rendered row as text, keyed by the column headers."""
        page, sel = self._page, self.cfg.selectors
        header = [h.strip().lower() for h in page.locator(sel["header"]).all_inner_texts()]
        if len(header) != len(_RAW_KEYS) or not header[0].startswith("time"):
            raise ValueError(f"unexpected table header {header}")
        cells = page.locator(sel["rows"]).evaluate_all(
            "rows => rows.map(r => Array.from(r.cells).map(c => c.innerText.trim()))")
        rows = [dict(zip(_RAW_KEYS, c)) for c in cells if len(c) == len(_RAW_KEYS)]
        if not rows:
            raise ValueError("table has no data rows")
        return rows

    # -- public API ---------------------------------------------------------
    def scrape_day(self, station: str, day: date, use_picker: bool = True) -> pd.DataFrame:
        """One station-day with retries + exponential backoff.

        The first attempt uses the date picker when a history page of the same
        station is already open; any retry reloads the page by URL. Never
        raises: on total failure an empty frame is returned and the error is
        logged, so one bad day cannot abort the run.
        """
        from playwright.sync_api import Error as PlaywrightError
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                on_station = f"/{station}/date/" in self._page.url
                if use_picker and on_station and attempt == 1:
                    self._pick_date(station, day)
                    method = "date_picker"
                else:
                    self._open(station, day)
                    method = "url"
                rows = self._read_table()
                self.method_log.append(method)
                df = pd.DataFrame(rows)
                df.insert(0, "date", day.isoformat())
                df.insert(0, "station", station)
                df["source"] = "wunderground.com"
                logger.info("%s %s: %d observations (%s)", station, day, len(df), method)
                return df
            except (PlaywrightError, TimeoutError, ValueError) as exc:
                msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
                logger.warning("%s %s attempt %d/%d failed: %s", station, day, attempt,
                               self.cfg.max_retries, msg)
                self._screenshot(f"{station}_{day}_try{attempt}")
                if attempt < self.cfg.max_retries:
                    time.sleep(self.cfg.backoff_base_s * 2 ** (attempt - 1))
        return pd.DataFrame()

    def scrape_range(self, station: str, start: date, end: date,
                     skip: Optional[set] = None) -> pd.DataFrame:
        """Every day from `start` to `end` for one station (days in `skip` are not re-fetched)."""
        frames = []
        day = start
        while day <= end:
            if not skip or (station, day.isoformat()) not in skip:
                frames.append(self.scrape_day(station, day))
                time.sleep(random.uniform(*self.cfg.polite_delay_s))   # be polite
            day += timedelta(days=1)
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _screenshot(self, name: str) -> None:
        """Save what the browser saw when a step failed (debugging aid)."""
        if not self.cfg.screenshot_dir or self._page is None:
            return
        try:
            self.cfg.screenshot_dir.mkdir(parents=True, exist_ok=True)
            self._page.screenshot(path=str(self.cfg.screenshot_dir / f"{name}.png"))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point used by predictive_engine.py and app.py
# ---------------------------------------------------------------------------
def cctv_date_range() -> tuple[date, date]:
    """First and last calendar day covered by the CCTV table."""
    if not CCTV_CLEAN_CSV.exists():
        raise FileNotFoundError("Run run_real.py first (needs data/cctv_clean.csv).")
    ts = pd.read_csv(CCTV_CLEAN_CSV, usecols=["timestamp"], parse_dates=["timestamp"])["timestamp"]
    return ts.min().date(), ts.max().date()


def get_weather_data(start: Optional[date] = None, end: Optional[date] = None,
                     config: Optional[ScraperConfig] = None, refresh: bool = False,
                     save: bool = True) -> pd.DataFrame:
    """Scrape (or load from cache) the weather for the CCTV period.

    The raw page text is kept in data/weather_raw.csv; station-days already
    there are not requested again unless `refresh=True`.
    """
    cfg = config or ScraperConfig()
    if start is None or end is None:
        start, end = cctv_date_range()
    cached = pd.DataFrame()
    if WEATHER_RAW_CSV.exists() and not refresh:
        cached = pd.read_csv(WEATHER_RAW_CSV, dtype=str)
    done = set(zip(cached["station"], cached["date"])) if len(cached) else set()
    n_days = (end - start).days + 1
    wanted = {(s, (start + timedelta(days=i)).isoformat()) for s in cfg.stations for i in range(n_days)}

    frames = [cached] if len(cached) else []
    if wanted - done:
        logger.info("Scraping %d station-days (%d already cached)", len(wanted - done), len(wanted & done))
        with WeatherScraper(cfg) as scraper:
            for station in cfg.stations:
                new = scraper.scrape_range(station, start, end, skip=done)
                if not new.empty:
                    frames.append(new)
            logger.info("Pages reached by: %s", pd.Series(scraper.method_log).value_counts().to_dict())
    if not frames:
        raise RuntimeError("No weather could be scraped. Look at data/scrape_errors/*.png, "
                           "check the selectors in ScraperConfig and your network.")
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(["station", "date", "time"])
    weather = structure_observations(raw)
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(WEATHER_RAW_CSV, index=False)
        weather.to_csv(WEATHER_CSV, index=False)
    return weather


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Scrape half-hourly Bangkok weather history")
    ap.add_argument("--start", type=date.fromisoformat, default=None, help="YYYY-MM-DD (default: CCTV period)")
    ap.add_argument("--end", type=date.fromisoformat, default=None)
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and scrape again")
    args = ap.parse_args()

    df = get_weather_data(args.start, args.end, ScraperConfig(headless=not args.headed), args.refresh)
    print(f"\n{len(df):,} observations saved to {WEATHER_CSV}")
    print(df.groupby("station").agg(first=("timestamp", "min"), last=("timestamp", "max"),
                                    rows=("timestamp", "size"), rain_obs=("is_rain", "sum")).to_string())
    print("\nConditions seen:\n", df["condition"].value_counts().to_string())
