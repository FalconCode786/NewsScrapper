import re
import time
import hashlib
import logging
import threading
from datetime import datetime, timezone
from typing import Optional

import feedparser
import requests
from bs4 import BeautifulSoup
from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

CACHE_DURATION = 300          # seconds before a full re-scrape (5 min)
REQUEST_TIMEOUT = 12          # HTTP timeout per feed
MAX_ARTICLES_PER_FEED = 15    # cap articles per RSS source
HF_MODEL = "typeform/distilbert-base-uncased-mnli"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"

# ---------------------------------------------------------------------------
# News sources — all free & public RSS / Atom feeds
# ---------------------------------------------------------------------------

NEWS_SOURCES = [
    # General / World
    {"name": "BBC Top Stories",      "url": "http://feeds.bbci.co.uk/news/rss.xml",
        "hint": "world"},
    {"name": "BBC World",            "url": "http://feeds.bbci.co.uk/news/world/rss.xml",
        "hint": "world"},
    {"name": "Reuters World",        "url": "https://feeds.reuters.com/reuters/worldNews",
        "hint": "world"},
    {"name": "Al Jazeera",           "url": "https://www.aljazeera.com/xml/rss/all.xml",
        "hint": "world"},
    {"name": "NPR News",             "url": "https://feeds.npr.org/1001/rss.xml",
        "hint": "world"},
    # Technology
    {"name": "TechCrunch",           "url": "https://techcrunch.com/feed/",
        "hint": "technology"},
    {"name": "The Verge",            "url": "https://www.theverge.com/rss/index.xml",
        "hint": "technology"},
    {"name": "BBC Technology",       "url": "http://feeds.bbci.co.uk/news/technology/rss.xml",
        "hint": "technology"},
    {"name": "Wired",                "url": "https://www.wired.com/feed/rss",
        "hint": "technology"},
    {"name": "Ars Technica",         "url": "http://feeds.arstechnica.com/arstechnica/index",
        "hint": "technology"},
    # Business
    {"name": "BBC Business",         "url": "http://feeds.bbci.co.uk/news/business/rss.xml",
        "hint": "business"},
    {"name": "Reuters Business",     "url": "https://feeds.reuters.com/reuters/businessNews",
        "hint": "business"},
    {"name": "CNBC",
        "url": "https://www.cnbc.com/id/100003114/device/rss/rss.html",         "hint": "business"},
    # Sports
    {"name": "BBC Sport",            "url": "http://feeds.bbci.co.uk/sport/rss.xml",
        "hint": "sports"},
    {"name": "ESPN",                 "url": "https://www.espn.com/espn/rss/news",
        "hint": "sports"},
    {"name": "Sky Sports",           "url": "https://www.skysports.com/rss/12040",
        "hint": "sports"},
    # Health
    {"name": "BBC Health",           "url": "http://feeds.bbci.co.uk/news/health/rss.xml",
        "hint": "health"},
    {"name": "Reuters Health",       "url": "https://feeds.reuters.com/reuters/healthNews",
        "hint": "health"},
    {"name": "WHO News",             "url": "https://www.who.int/rss-feeds/news-english.xml",
        "hint": "health"},
    # Science
    {"name": "BBC Science",
        "url": "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml", "hint": "science"},
    {"name": "NASA Breaking News",   "url": "https://www.nasa.gov/rss/dyn/breaking_news.rss",
        "hint": "science"},
    {"name": "New Scientist",        "url": "https://www.newscientist.com/feed/home/",
        "hint": "science"},
    {"name": "Science Daily",        "url": "https://www.sciencedaily.com/rss/all.xml",
        "hint": "science"},
    # Entertainment
    {"name": "Entertainment Weekly", "url": "https://entertainmentweekly.com/category/movies/feed/",
        "hint": "entertainment"},
    {"name": "Hollywood Reporter",   "url": "https://www.hollywoodreporter.com/feed/",
        "hint": "entertainment"},
    {"name": "Variety",              "url": "https://variety.com/feed/",
        "hint": "entertainment"},
    # Politics
    {"name": "BBC Politics",         "url": "http://feeds.bbci.co.uk/news/politics/rss.xml",
        "hint": "politics"},
    {"name": "Reuters Politics",     "url": "https://feeds.reuters.com/Reuters/PoliticsNews",
        "hint": "politics"},
    {"name": "The Hill",             "url": "https://thehill.com/feed/",
        "hint": "politics"},
]

# ---------------------------------------------------------------------------
# Keyword-based categoriser (primary, instant, no network)
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "technology": [
        "tech", "ai", "artificial intelligence", "machine learning", "software",
        "hardware", "computer", "digital", "cyber", "internet", "app", "startup",
        "robot", "automation", "cloud", "5g", "quantum", "semiconductor", "chip",
        "smartphone", "gadget", "programming", "developer", "open source", "data",
        "algorithm", "neural", "gpt", "llm", "silicon valley", "elon musk tech",
    ],
    "business": [
        "business", "economy", "market", "stock", "finance", "trade", "company",
        "corporate", "investment", "bank", "revenue", "profit", "gdp", "inflation",
        "recession", "cryptocurrency", "bitcoin", "ethereum", "wall street", "nasdaq",
        "earnings", "merger", "acquisition", "ipo", "startup funding", "venture",
    ],
    "sports": [
        "sport", "football", "soccer", "basketball", "tennis", "cricket", "baseball",
        "olympic", "athlete", "match", "game", "tournament", "championship", "league",
        "nfl", "nba", "fifa", "ufc", "boxing", "golf", "formula 1", "f1", "cycling",
        "swimming", "rugby", "volleyball", "hockey", "esports", "world cup",
    ],
    "politics": [
        "politic", "government", "election", "president", "congress", "senate",
        "democrat", "republican", "vote", "policy", "law", "legislation", "minister",
        "parliament", "white house", "kremlin", "ngo", "sanctions", "treaty", "nato",
        "un", "united nations", "embassy", "diplomat", "campaign", "ballot", "trump",
        "biden", "white house", "supreme court",
    ],
    "health": [
        "health", "medical", "hospital", "disease", "doctor", "medicine", "treatment",
        "vaccine", "mental health", "nutrition", "fitness", "cancer", "diabetes",
        "covid", "virus", "pandemic", "epidemic", "surgery", "pharmacy", "clinical",
        "study health", "obesity", "drug approval", "fda", "who health",
    ],
    "science": [
        "science", "research", "study", "discovery", "space", "nasa", "climate",
        "environment", "biology", "physics", "chemistry", "geology", "astronomy",
        "planet", "mars", "moon", "black hole", "genome", "dna", "fossil", "evolution",
        "ocean", "weather", "earthquake", "volcano", "species", "experiment",
    ],
    "entertainment": [
        "entertainment", "movie", "music", "celebrity", "film", "actor", "singer",
        "award", "concert", "show", "television", "streaming", "netflix", "disney",
        "oscar", "grammy", "emmy", "box office", "album", "tour", "festival",
        "hollywood", "bollywood", "trailer", "review", "tv series", "podcast",
    ],
    "world": [
        "world", "international", "global", "country", "nation", "war", "conflict",
        "diplomacy", "refugee", "migration", "protest", "crisis", "coup", "terror",
        "attack", "explosion", "ceasefire", "troops", "military", "foreign",
    ],
}

ALL_CATEGORY_LABELS = list(CATEGORY_KEYWORDS.keys())

# ---------------------------------------------------------------------------
# In-memory cache (thread-safe)
# ---------------------------------------------------------------------------

_cache: dict = {
    "articles": [],
    "last_updated": 0.0,
    "is_fetching": False,
}
_cache_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _clean_html(raw: str) -> str:
    """Strip HTML tags and normalise whitespace."""
    if not raw:
        return ""
    try:
        text = BeautifulSoup(raw, "lxml").get_text(separator=" ")
    except Exception:
        text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", text).strip()


def _article_id(url: str) -> str:
    return hashlib.md5(url.encode("utf-8", errors="replace")).hexdigest()


def _extract_image(entry: feedparser.FeedParserDict) -> str:
    """Best-effort image URL from a feed entry."""
    # media:thumbnail / media:content
    for media_key in ("media_thumbnail", "media_content"):
        items = entry.get(media_key, [])
        if items and isinstance(items, list):
            url = items[0].get("url", "")
            if url:
                return url

    # enclosures
    for enc in entry.get("enclosures", []):
        if enc.get("type", "").startswith("image") and enc.get("href"):
            return enc["href"]

    # Parse first <img> in summary
    summary = entry.get("summary", "") or entry.get(
        "content", [{}])[0].get("value", "")
    if summary:
        try:
            soup = BeautifulSoup(summary, "lxml")
            img = soup.find("img")
            if img and img.get("src"):
                return img["src"]
        except Exception:
            pass

    return ""


def _parse_date(entry: feedparser.FeedParserDict) -> str:
    """Return ISO-8601 date string or empty string."""
    for key in ("published_parsed", "updated_parsed"):
        t = entry.get(key)
        if t:
            try:
                dt = datetime(*t[:6], tzinfo=timezone.utc)
                return dt.isoformat()
            except Exception:
                pass
    return ""


# ---------------------------------------------------------------------------
# Categorisation
# ---------------------------------------------------------------------------

def _keyword_score(text: str) -> dict[str, int]:
    text_lower = text.lower()
    return {
        cat: sum(1 for kw in kws if kw in text_lower)
        for cat, kws in CATEGORY_KEYWORDS.items()
    }


def _keyword_classify(title: str, description: str) -> tuple[str, int]:
    text = f"{title} {description}"
    scores = _keyword_score(text)
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    return best, scores[best]


def _hf_classify(text: str) -> Optional[str]:
    """Zero-shot classify via HuggingFace free Inference API (no key needed).
    Returns None on any failure so the caller can fall back gracefully."""
    try:
        payload = {
            "inputs": text[:512],
            "parameters": {"candidate_labels": ALL_CATEGORY_LABELS},
        }
        resp = requests.post(HF_API_URL, json=payload, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and "labels" in data:
                return data["labels"][0]
        # 503 means model is loading — ignore silently
    except Exception:
        pass
    return None


def categorise(title: str, description: str, hint: str) -> str:
    """Multi-stage categorisation.

    1. If the RSS feed already provides a strong hint (dedicated feed), use it.
    2. Otherwise run keyword scoring.
    3. If confidence is low (score < 2), call HuggingFace zero-shot API.
    4. Final fallback: keyword winner or 'world'.
    """
    # combine for keyword scoring
    kw_cat, kw_score = _keyword_classify(title, description)

    if kw_score >= 3:
        return kw_cat          # High confidence — skip network call

    # Medium confidence: trust the feed hint if it makes sense
    if hint and hint in ALL_CATEGORY_LABELS and kw_score >= 1:
        return hint

    # Low confidence — try HuggingFace
    hf_cat = _hf_classify(f"{title}. {description[:200]}")
    if hf_cat and hf_cat in ALL_CATEGORY_LABELS:
        return hf_cat

    # Ultimate fallback
    if kw_score > 0:
        return kw_cat
    if hint and hint in ALL_CATEGORY_LABELS:
        return hint
    return "world"


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------

def _scrape_feed(source: dict) -> list[dict]:
    """Fetch and parse a single RSS feed; returns a list of article dicts."""
    articles: list[dict] = []
    try:
        feed = feedparser.parse(
            source["url"],
            request_headers={
                "User-Agent": (
                    "Mozilla/5.0 (compatible; NewsAggregatorBot/1.0)"
                )
            },
        )
        if feed.bozo and not feed.entries:
            logger.warning("Bozo feed (parse error): %s", source["url"])
            return articles

        for entry in feed.entries[:MAX_ARTICLES_PER_FEED]:
            try:
                url = entry.get("link", "").strip()
                if not url:
                    continue

                title = _clean_html(entry.get("title", "")).strip()
                if not title:
                    continue

                raw_summary = (
                    entry.get("summary")
                    or (entry.get("content") or [{}])[0].get("value", "")
                    or ""
                )
                description = _clean_html(raw_summary)[:400]

                category = categorise(title, description,
                                      source.get("hint", "world"))
                image = _extract_image(entry)
                pub_date = _parse_date(entry)

                articles.append(
                    {
                        "id": _article_id(url),
                        "title": title,
                        "description": description or "Click to read the full article.",
                        "url": url,
                        "image": image,
                        "category": category,
                        "source": source["name"],
                        "published": pub_date,
                    }
                )
            except Exception as e:
                logger.debug("Skipping entry in %s: %s", source["name"], e)

    except Exception as e:
        logger.error("Failed to fetch %s: %s", source["url"], e)

    return articles


def _deduplicate(articles: list[dict]) -> list[dict]:
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    out: list[dict] = []
    for a in articles:
        norm_title = re.sub(r"\s+", " ", a["title"].lower().strip())
        if a["id"] in seen_ids or norm_title in seen_titles:
            continue
        seen_ids.add(a["id"])
        seen_titles.add(norm_title)
        out.append(a)
    return out


def scrape_all(use_threads: bool = True) -> list[dict]:
    """Scrape all sources and return deduplicated, sorted articles."""
    all_articles: list[dict] = []

    if use_threads:
        results: list[list[dict]] = [[] for _ in NEWS_SOURCES]

        def worker(idx: int, src: dict) -> None:
            results[idx] = _scrape_feed(src)

        threads = [
            threading.Thread(target=worker, args=(i, src), daemon=True)
            for i, src in enumerate(NEWS_SOURCES)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=REQUEST_TIMEOUT + 5)

        for r in results:
            all_articles.extend(r)
    else:
        for src in NEWS_SOURCES:
            all_articles.extend(_scrape_feed(src))

    all_articles = _deduplicate(all_articles)

    # Sort: articles with images first, then by date (newest first)
    all_articles.sort(
        key=lambda a: (
            0 if a.get("image") else 1,
            a.get("published", ""),
        ),
        reverse=False,
    )
    # Re-sort published desc (the tuple sort above is a stable multi-key sort)
    all_articles.sort(key=lambda a: a.get("published", ""), reverse=True)

    logger.info("Scraped %d unique articles.", len(all_articles))
    return all_articles


# ---------------------------------------------------------------------------
# Background auto-refresh
# ---------------------------------------------------------------------------

def _refresh_cache_if_stale() -> None:
    with _cache_lock:
        if _cache["is_fetching"]:
            return
        age = time.time() - _cache["last_updated"]
        if age < CACHE_DURATION and _cache["articles"]:
            return
        _cache["is_fetching"] = True

    try:
        articles = scrape_all()
    except Exception as e:
        logger.error("scrape_all failed: %s", e)
        articles = []
    finally:
        with _cache_lock:
            if articles:
                _cache["articles"] = articles
                _cache["last_updated"] = time.time()
            _cache["is_fetching"] = False


def _background_refresh() -> None:
    """Runs forever in a daemon thread, refreshing the cache every CACHE_DURATION."""
    while True:
        try:
            _refresh_cache_if_stale()
        except Exception as e:
            logger.error("Background refresh error: %s", e)
        time.sleep(60)  # check every minute; actual refresh only when stale


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/news")
def api_news():
    _refresh_cache_if_stale()

    with _cache_lock:
        articles = list(_cache["articles"])
        last_updated = _cache["last_updated"]
        is_fetching = _cache["is_fetching"]

    # --- filters ---
    category = request.args.get("category", "all").strip().lower()
    search = request.args.get("search", "").strip().lower()
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(50, max(1, int(request.args.get("per_page", 20))))

    if category != "all" and category in ALL_CATEGORY_LABELS:
        articles = [a for a in articles if a["category"] == category]

    if search:
        articles = [
            a for a in articles
            if search in a["title"].lower() or search in a["description"].lower()
        ]

    total = len(articles)
    start = (page - 1) * per_page
    end = start + per_page
    page_articles = articles[start:end]

    return jsonify(
        {
            "articles": page_articles,
            "total": total,
            "page": page,
            "per_page": per_page,
            "pages": max(1, -(-total // per_page)),  # ceiling division
            "last_updated": (
                datetime.fromtimestamp(
                    last_updated, tz=timezone.utc).isoformat()
                if last_updated
                else None
            ),
            "is_fetching": is_fetching,
            "categories": ALL_CATEGORY_LABELS,
        }
    )


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Force-expire the cache and trigger a fresh scrape asynchronously."""
    with _cache_lock:
        _cache["last_updated"] = 0.0   # expire immediately

    thread = threading.Thread(target=_refresh_cache_if_stale, daemon=True)
    thread.start()

    return jsonify({"status": "refresh_started"})


@app.route("/api/stats")
def api_stats():
    with _cache_lock:
        articles = _cache["articles"]
        last_updated = _cache["last_updated"]
        is_fetching = _cache["is_fetching"]

    counts: dict[str, int] = {}
    for a in articles:
        counts[a["category"]] = counts.get(a["category"], 0) + 1

    return jsonify(
        {
            "total": len(articles),
            "by_category": counts,
            "sources": len(NEWS_SOURCES),
            "last_updated": (
                datetime.fromtimestamp(
                    last_updated, tz=timezone.utc).isoformat()
                if last_updated
                else None
            ),
            "is_fetching": is_fetching,
        }
    )


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def _startup() -> None:
    """Launch background threads; initial scrape is non-blocking so the
    first HTTP request is served immediately (returns empty data while
    articles are being fetched in the background)."""
    logger.info("Scheduling initial news scrape in background …")
    # Run the first scrape in a one-shot thread so startup is instant
    initial = threading.Thread(
        target=_refresh_cache_if_stale, daemon=True, name="initial-scrape")
    initial.start()
    bg = threading.Thread(target=_background_refresh,
                          daemon=True, name="bg-refresh")
    bg.start()
    logger.info("Background refresh thread started.")


if __name__ == "__main__":
    _startup()
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
else:
    # When imported by a WSGI server (e.g. gunicorn / vercel)
    _startup()
