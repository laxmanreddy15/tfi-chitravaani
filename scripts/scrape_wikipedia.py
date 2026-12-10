#!/usr/bin/env python3
"""
Scrape Tollywood movie data from Wikipedia for TFI ChitraVaani.

Uses Wikipedia's "List of Telugu films of [year]" pages as the starting point,
then scrapes individual movie pages for detailed infobox data, songs, awards,
and interesting facts.

Usage:
    python scripts/scrape_wikipedia.py [--target N] [--start-year YYYY] [--end-year YYYY] [--delay SECS]

Requirements:
    pip install requests beautifulsoup4
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import os
import re
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "movies.json")
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_BASE = "https://en.wikipedia.org"
USER_AGENT = "TFI-ChitraVaani-Scraper/1.0 (Educational Project; github.com/tfi-chitravaani)"
MAX_PER_YEAR = 20
MAX_RETRIES = 5
RATE_LIMIT_COOLDOWN = 30  # seconds to wait after a 429 before retrying

_delay = 3.0  # default, overridable via --delay


# --------------------------------------------------
# HTTP helpers
# --------------------------------------------------
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def _wait(secs):
    """Sleep for the given number of seconds, printing a dot every 10s."""
    end = time.time() + secs
    while time.time() < end:
        remaining = end - time.time()
        chunk = min(10, remaining)
        time.sleep(chunk)
        if remaining > 10:
            print(".", end="", flush=True)
    print()


def api_parse(title):
    """Fetch rendered HTML of a Wikipedia page via the MediaWiki API.

    Returns a BeautifulSoup object or None on failure.
    Retries with exponential back-off on HTTP 429 / transient errors.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(
                WIKI_API,
                params={
                    "action": "parse",
                    "page": title,
                    "prop": "text",
                    "redirects": "1",
                    "disabletoc": "1",
                    "format": "json",
                },
                timeout=30,
            )
            if resp.status_code == 429:
                wait = RATE_LIMIT_COOLDOWN * attempt
                print(f"  [429] Rate-limited on '{title}', cooling down {wait}s "
                      f"(attempt {attempt}/{MAX_RETRIES})")
                _wait(wait)
                continue
            resp.raise_for_status()
            time.sleep(_delay)
            data = resp.json()
            if "parse" in data:
                html = data["parse"]["text"].get("*", "")
                if html:
                    return BeautifulSoup(html, "html.parser")
            return None
        except requests.exceptions.RequestException as e:
            wait = _delay * (2 ** attempt)
            print(f"  [ERR] Attempt {attempt}/{MAX_RETRIES} for '{title}': {e}")
            if attempt < MAX_RETRIES:
                _wait(wait)
    return None


# --------------------------------------------------
# List page parsing
# --------------------------------------------------
def get_list_page_movies(year):
    """Parse 'List of Telugu films of YYYY' and extract movie entries."""
    title = f"List of Telugu films of {year}"
    soup = api_parse(title)
    if not soup:
        print(f"  [WARN] Could not fetch list page for {year}")
        return []

    movies = []
    tables = soup.find_all("table", class_="wikitable")

    for table in tables:
        header_row = table.find("tr")
        if not header_row:
            continue
        headers = [
            th.get_text(strip=True).lower() for th in header_row.find_all(["th", "td"])
        ]

        col_map = {}
        for i, h in enumerate(headers):
            if any(k in h for k in ("title", "film", "movie")):
                col_map["title"] = i
            elif "director" in h:
                col_map["director"] = i
            elif "music" in h:
                col_map["music"] = i
            elif any(k in h for k in ("cast", "starring", "actor")):
                col_map["cast"] = i
            elif any(k in h for k in ("producer", "production")):
                col_map["producer"] = i

        if "title" not in col_map:
            continue

        rows = table.find_all("tr")[1:]
        for row in rows:
            cells = row.find_all(["td", "th"])
            if len(cells) <= col_map.get("title", 0):
                continue

            title_cell = cells[col_map["title"]]
            link = title_cell.find("a")
            if not link or not link.get("href", "").startswith("/wiki/"):
                continue
            href = link["href"]
            if "redlink=1" in href or ":" in href:
                continue

            movie_name = link.get_text(strip=True)
            wiki_url = WIKI_BASE + href

            entry = {"movie_name": movie_name, "wiki_url": wiki_url}

            def cell_text(field):
                idx = col_map.get(field)
                if idx is not None and len(cells) > idx:
                    return cells[idx].get_text(strip=True)
                return ""

            entry["director"] = cell_text("director")
            entry["music_director"] = cell_text("music")
            entry["cast"] = cell_text("cast")
            entry["producer"] = cell_text("producer")

            movies.append(entry)

    return movies


# --------------------------------------------------
# Individual movie page parsing
# --------------------------------------------------
def parse_infobox(soup):
    """Parse the infobox table from a movie page."""
    info = {}
    infobox = soup.find("table", class_=re.compile(r"infobox"))
    if not infobox:
        return info

    for row in infobox.find_all("tr"):
        th = row.find("th")
        td = row.find("td")
        if not th or not td:
            continue

        label = th.get_text(strip=True).lower()
        value = td.get_text(strip=True)
        links = td.find_all("a", href=True)

        def first_link():
            for a in links:
                href = a.get("href", "")
                if href.startswith("/wiki/") and "redlink" not in href:
                    return WIKI_BASE + href
            return ""

        if "directed by" in label:
            info["director"] = value
            info["director_link"] = first_link()
        elif "produced by" in label:
            info["producer"] = value
        elif "music by" in label or "music director" in label or "music:" in label:
            info["music_director"] = value
            info["music_director_link"] = first_link()
        elif "starring" in label or "cast" in label:
            info["cast_raw"] = value
            cast_links = []
            for a in links:
                href = a.get("href", "")
                if href.startswith("/wiki/") and "redlink" not in href:
                    cast_links.append(WIKI_BASE + href)
            info["cast_links"] = cast_links
        elif "release date" in label or "released" in label or "release" in label:
            year_match = re.search(r"\b(19|20)\d{2}\b", value)
            if year_match:
                info["release_year"] = int(year_match.group())
        elif "lyricist" in label or "lyrics" in label:
            info["lyricist"] = value

    return info


def extract_songs(soup):
    """Extract song titles from the Soundtrack / Music section."""
    songs = []
    heading = None
    for tag in soup.find_all(["h2", "h3"]):
        text = tag.get_text(strip=True).lower()
        if any(k in text for k in ("soundtrack", "songs", "music", "track listing")):
            heading = tag
            break
    if not heading:
        return songs

    sibling = heading.find_next_sibling()
    while sibling and sibling.name not in ("h2", "h3"):
        if sibling.name in ("ul", "ol"):
            for li in sibling.find_all("li", recursive=False):
                raw = li.get_text(strip=True)
                cleaned = re.sub(r"^\d+[\.\)\s:]+", "", raw)
                cleaned = re.sub(r"\(.*?\)", "", cleaned).strip()
                cleaned = re.split(r"\s*[—–-]\s*", cleaned)[0].strip()
                if cleaned and len(cleaned) > 1:
                    songs.append(cleaned)
        sibling = sibling.find_next_sibling()
    return songs


def extract_awards(soup):
    """Extract awards from the Awards / Honours section."""
    awards = []
    heading = None
    for tag in soup.find_all(["h2", "h3"]):
        text = tag.get_text(strip=True).lower()
        if any(k in text for k in ("award", "honor", "honour", "accolade")):
            heading = tag
            break
    if not heading:
        return awards

    sibling = heading.find_next_sibling()
    while sibling and sibling.name not in ("h2", "h3"):
        if sibling.name in ("ul", "ol"):
            for li in sibling.find_all("li", recursive=False):
                text = li.get_text(strip=True)
                if text:
                    awards.append(text)
        sibling = sibling.find_next_sibling()
    return awards


def extract_intro(soup):
    """Extract first 1-2 sentences from the article introduction."""
    content = soup.find("div", class_="mw-parser-output")
    if not content:
        return ""

    sentences = []
    for p in content.find_all("p", recursive=False):
        text = p.get_text(strip=True)
        if not text or text.startswith("[") or len(text) < 20:
            continue
        text = re.sub(r"\[[\d\s,]+\]", "", text)
        sents = re.split(r"(?<=[.!?])\s+", text)
        for s in sents:
            s = s.strip()
            if s and len(s) > 10:
                sentences.append(s)
        if len(sentences) >= 2:
            break
    return " ".join(sentences[:2])


def extract_lyricist_from_soundtrack(soup):
    """Try to find lyricist names from soundtrack section text."""
    if soup is None:
        return ""
    heading = None
    for tag in soup.find_all(["h2", "h3"]):
        text = tag.get_text(strip=True).lower()
        if any(k in text for k in ("soundtrack", "songs", "music")):
            heading = tag
            break
    if not heading:
        return ""

    lyricists = set()
    sibling = heading.find_next_sibling()
    while sibling and sibling.name not in ("h2", "h3"):
        text = sibling.get_text(" ", strip=True) if sibling else ""
        matches = re.findall(
            r"(?:lyricist|lyrics\s+by|lyrics?:)\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
            text,
            re.IGNORECASE,
        )
        for m in matches:
            lyricists.add(m.strip())
        sibling = sibling.find_next_sibling()
    return ", ".join(sorted(lyricists)) if lyricists else ""


# --------------------------------------------------
# Build movie entry in target schema
# --------------------------------------------------
def build_movie_entry(list_entry, details):
    """Assemble the final movie dict in the exact TFI ChitraVaani schema."""
    director = details.get("director") or list_entry.get("director", "")
    producer = details.get("producer") or list_entry.get("producer", "")
    music_dir = details.get("music_director") or list_entry.get("music_director", "")
    cast = details.get("cast_raw") or list_entry.get("cast", "")
    lyricist = details.get("lyricist") or extract_lyricist_from_soundtrack(
        details.get("_soup")
    )
    release_year = details.get("release_year") or 0
    wiki_url = list_entry.get("wiki_url", "")

    cast_links = details.get("cast_links", [])
    lead_actor_link = cast_links[0] if cast_links else ""

    return {
        "movie_name": list_entry["movie_name"],
        "director": director,
        "producer": producer,
        "music_director": music_dir,
        "lyricist": lyricist,
        "cast": cast,
        "release_year": release_year,
        "songs_list": details.get("songs_list", []),
        "awards": details.get("awards", []),
        "imdb_rating": None,
        "interesting_facts": details.get("interesting_facts", ""),
        "wikipedia_links": {
            "movie": wiki_url,
            "director": details.get("director_link", ""),
            "music_director": details.get("music_director_link", ""),
            "lead_actor": lead_actor_link,
        },
    }


# --------------------------------------------------
# Data persistence
# --------------------------------------------------
def load_existing():
    """Load existing movies from data file."""
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"[WARN] {DATA_FILE} is invalid JSON; starting fresh")
    return []


def save_movies(movies):
    """Atomically save movies to data file."""
    tmp = DATA_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(movies, f, indent=2, ensure_ascii=False)
    os.replace(tmp, DATA_FILE)


def validate(movies):
    """Run validation checks on the dataset."""
    print("\n=== Validation ===")
    names = [m["movie_name"] for m in movies]
    seen = set()
    dupes = []
    for n in names:
        key = n.lower().strip()
        if key in seen:
            dupes.append(n)
        seen.add(key)
    if dupes:
        print(f"[WARN] Duplicate movie names found: {set(dupes)}")
    else:
        print("[OK] No duplicate movie names")

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    print(f"[OK] Valid JSON with {len(loaded)} entries")

    required_keys = {
        "movie_name", "director", "producer", "music_director",
        "lyricist", "cast", "release_year", "songs_list", "awards",
        "imdb_rating", "interesting_facts", "wikipedia_links",
    }
    missing = 0
    for m in loaded:
        if not required_keys.issubset(m.keys()):
            missing += 1
    if missing:
        print(f"[WARN] {missing} entries missing schema fields")
    else:
        print("[OK] All entries conform to schema")


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    global _delay

    parser = argparse.ArgumentParser(description="Scrape Tollywood movies from Wikipedia")
    parser.add_argument("--target", type=int, default=250, help="Target total movie count")
    parser.add_argument("--start-year", type=int, default=2000, help="Start year (inclusive)")
    parser.add_argument("--end-year", type=int, default=2027, help="End year (exclusive)")
    parser.add_argument("--delay", type=float, default=3.0, help="Seconds between requests")
    args = parser.parse_args()
    _delay = args.delay

    existing = load_existing()
    existing_names = {m["movie_name"].lower().strip() for m in existing}
    all_movies = list(existing)
    total_new = 0

    print(f"Starting scrape: target={args.target}, years={args.start_year}-{args.end_year - 1}")
    print(f"Delay: {_delay}s between requests, {RATE_LIMIT_COOLDOWN}s cooldown on 429")
    print(f"Existing dataset: {len(existing)} movies\n")

    for year in range(args.start_year, args.end_year):
        if len(all_movies) >= args.target:
            print(f"\nReached target of {args.target} movies. Stopping.")
            break

        print(f"=== Year {year} ===")
        list_movies = get_list_page_movies(year)
        print(f"  Found {len(list_movies)} films on list page")

        added_this_year = 0
        for entry in list_movies:
            if len(all_movies) >= args.target:
                break
            if entry["movie_name"].lower().strip() in existing_names:
                continue

            print(f"  [{len(all_movies) + 1}] Scraping: {entry['movie_name']}...")
            page_soup = api_parse(entry["movie_name"])
            if page_soup is None:
                print(f"    [WARN] Could not fetch movie page, using list data only")
                details = {}
            else:
                details = parse_infobox(page_soup)
                details["songs_list"] = extract_songs(page_soup)
                details["awards"] = extract_awards(page_soup)
                details["interesting_facts"] = extract_intro(page_soup)
                details["_soup"] = page_soup

            movie = build_movie_entry(entry, details)
            details.pop("_soup", None)

            if not movie["director"] and not movie["cast"]:
                print(f"    [SKIP] Insufficient data")
                continue

            all_movies.append(movie)
            existing_names.add(movie["movie_name"].lower().strip())
            added_this_year += 1
            total_new += 1

            if total_new % 20 == 0:
                save_movies(all_movies)
                print(f"    [PROGRESS] {len(all_movies)} total movies saved")

        print(f"  +{added_this_year} from {year} (total: {len(all_movies)})")

    save_movies(all_movies)
    print(f"\n=== Scrape complete: {len(all_movies)} total movies ({total_new} new) ===")
    validate(all_movies)


if __name__ == "__main__":
    main()
