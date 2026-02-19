from flask import Flask, jsonify, render_template, request
import requests
from bs4 import BeautifulSoup
import feedparser
import threading
import time
import json
import re
from datetime import datetime
from urllib.parse import urljoin, urlparse
import hashlib
import logging
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ─── Hugging Face Models ────────────────────────────────────────────────────
# Zero-shot classification for category detection (no API key needed)
classifier = None
summarizer = None


def load_models():
    global classifier, summarizer
    try:
        logger.info("Loading zero-shot classification model...")
        classifier = pipeline("zero-shot-classification",
                              model="facebook/bart-large-mnli")
        logger.info("Classification model loaded!")
    except Exception as e:
        logger.warning(f"Could not load classifier: {e}")
    try:
        logger.info("Loading summarization model...")
        summarizer = pipeline(
            "summarization", model="sshleifer/distilbart-cnn-12-6")
        logger.info("Summarization model loaded!")
    except Exception as e:
        logger.warning(f"Could not load summarizer: {e}")


# Load models in background
threading.Thread(target=load_models, daemon=True).start()

# ─── News Sources (RSS Feeds - No API keys needed) ──────────────────────────
RSS_FEEDS = {
    "BBC News": "http://feeds.bbci.co.uk/news/rss.xml",
    "BBC World": "http://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC Technology": "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "BBC Business": "http://feeds.bbci.co.uk/news/business/rss.xml",
    "BBC Health": "http://feeds.bbci.co.uk/news/health/rss.xml",
    "BBC Science": "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "Reuters": "https://feeds.reuters.com/reuters/topNews",
    "Reuters World": "https://feeds.reuters.com/Reuters/worldNews",
    "Reuters Tech": "https://feeds.reuters.com/reuters/technologyNews",
    "Reuters Business": "https://feeds.reuters.com/reuters/businessNews",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
    "NPR News": "https://feeds.npr.org/1001/rss.xml",
    "NPR World": "https://feeds.npr.org/1004/rss.xml",
    "NPR Tech": "https://feeds.npr.org/1019/rss.xml",
    "The Guardian World": "https://www.theguardian.com/world/rss",
    "The Guardian Tech": "https://www.theguardian.com/uk/technology/rss",
    "The Guardian Business": "https://www.theguardian.com/us/business/rss",
    "The Guardian Science": "https://www.theguardian.com/science/rss",
    "The Guardian Environment": "https://www.theguardian.com/environment/rss",
    "The Guardian Sports": "https://www.theguardian.com/sport/rss",
    "CNN": "http://rss.cnn.com/rss/edition.rss",
    "CNN World": "http://rss.cnn.com/rss/edition_world.rss",
    "CNN Tech": "http://rss.cnn.com/rss/edition_technology.rss",
    "Fox News": "https://moxie.foxnews.com/google-publisher/latest.xml",
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "Tech Crunch": "https://techcrunch.com/feed/",
    "Wired": "https://www.wired.com/feed/rss",
    "The Verge": "https://www.theverge.com/rss/index.xml",
    "Ars Technica": "http://feeds.arstechnica.com/arstechnica/index",
    "NASA": "https://www.nasa.gov/rss/dyn/breaking_news.rss",
    "Science Daily": "https://www.sciencedaily.com/rss/all.xml",
    "ESPN": "https://www.espn.com/espn/rss/news",
    "Sky Sports": "https://www.skysports.com/rss/12040",
    "Hacker News": "https://hnrss.org/frontpage",
    "The Atlantic": "https://www.theatlantic.com/feed/all/",
    "Time": "https://time.com/feed/",
    "New Scientist": "https://www.newscientist.com/feed/home/",
    "Bloomberg Tech": "https://feeds.bloomberg.com/technology/news.rss",
    "Forbes Tech": "https://www.forbes.com/innovation/feed2/",
}

CATEGORIES = [
    "Technology", "Politics", "Business", "Science", "Health",
    "Sports", "Entertainment", "World", "Environment", "Education"
]

# ─── In-memory cache ─────────────────────────────────────────────────────────
news_cache = {
    "articles": [],
    "last_updated": None,
    "is_scraping": False,
    "stats": {"total": 0, "sources": 0, "categories": {}}
}


def get_article_id(url):
    return hashlib.md5(url.encode()).hexdigest()[:12]


def classify_article(title, description=""):
    """Use HuggingFace zero-shot classification or keyword fallback"""
    text = f"{title}. {description}"[:512]

    # Try HuggingFace classifier first
    if classifier:
        try:
            result = classifier(text, CATEGORIES, multi_label=False)
            return result['labels'][0], round(result['scores'][0] * 100, 1)
        except:
            pass

    # Keyword fallback (better than nothing)
    text_lower = text.lower()
    keyword_map = {
        "Technology": ["tech", "ai", "software", "digital", "cyber", "robot", "app", "computer", "internet", "data", "hack", "code", "startup", "silicon", "quantum", "chip", "semiconductor"],
        "Politics": ["government", "president", "election", "vote", "congress", "senate", "democrat", "republican", "parliament", "minister", "policy", "law", "political", "campaign", "trump", "biden"],
        "Business": ["stock", "market", "economy", "finance", "investment", "trade", "company", "corporate", "revenue", "profit", "gdp", "inflation", "bank", "merger", "ipo", "startup"],
        "Science": ["research", "study", "scientist", "discover", "space", "nasa", "climate", "physics", "biology", "chemistry", "fossil", "evolution", "genome", "experiment"],
        "Health": ["health", "medical", "disease", "vaccine", "hospital", "doctor", "cancer", "covid", "drug", "treatment", "patient", "mental", "diet", "obesity", "virus"],
        "Sports": ["sport", "game", "match", "player", "team", "champion", "league", "fifa", "nba", "nfl", "olympic", "tournament", "score", "goal", "win", "loss"],
        "Entertainment": ["movie", "film", "music", "celebrity", "award", "oscar", "grammy", "actor", "singer", "show", "tv", "streaming", "netflix", "album", "concert"],
        "Environment": ["climate", "environment", "pollution", "carbon", "renewable", "species", "extinction", "forest", "ocean", "green", "sustainability", "energy", "solar", "wind"],
        "World": ["war", "conflict", "crisis", "international", "united nations", "nato", "refugee", "diplomacy", "sanctions", "territory", "border"],
        "Education": ["school", "university", "student", "teacher", "education", "college", "degree", "learning", "curriculum", "scholarship"],
    }

    scores = {cat: 0 for cat in CATEGORIES}
    for cat, keywords in keyword_map.items():
        for kw in keywords:
            if kw in text_lower:
                scores[cat] += 1

    best = max(scores, key=scores.get)
    confidence = min(scores[best] * 15, 95) if scores[best] > 0 else 40
    return (best if scores[best] > 0 else "World"), confidence


def summarize_article(text):
    """Use HuggingFace summarizer or return trimmed text"""
    if summarizer and len(text) > 200:
        try:
            result = summarizer(
                text[:1000], max_length=80, min_length=30, do_sample=False)
            return result[0]['summary_text']
        except:
            pass
    # Fallback: first 200 chars
    return text[:200].rsplit(' ', 1)[0] + "..." if len(text) > 200 else text


def scrape_rss_feed(source_name, feed_url):
    """Scrape a single RSS feed"""
    articles = []
    try:
        feed = feedparser.parse(feed_url)
        for entry in feed.entries[:8]:  # max 8 per source
            try:
                title = entry.get('title', '').strip()
                link = entry.get('link', '')
                description = BeautifulSoup(entry.get('summary', entry.get(
                    'description', '')), 'html.parser').get_text()[:500]
                pub_date = entry.get('published', entry.get('updated', ''))

                if not title or not link:
                    continue

                # Parse date
                try:
                    if hasattr(entry, 'published_parsed') and entry.published_parsed:
                        dt = datetime(*entry.published_parsed[:6])
                        pub_date = dt.strftime("%b %d, %Y %H:%M")
                    else:
                        pub_date = datetime.now().strftime("%b %d, %Y %H:%M")
                except:
                    pub_date = datetime.now().strftime("%b %d, %Y %H:%M")

                # Classify
                category, confidence = classify_article(title, description)

                # Get image
                image_url = None
                if 'media_content' in entry:
                    for media in entry.get('media_content', []):
                        if media.get('type', '').startswith('image'):
                            image_url = media.get('url')
                            break
                if not image_url and 'links' in entry:
                    for lnk in entry.get('links', []):
                        if lnk.get('type', '').startswith('image'):
                            image_url = lnk.get('href')
                            break
                if not image_url:
                    # Use a category-based placeholder
                    placeholders = {
                        "Technology": "https://images.unsplash.com/photo-1518770660439-4636190af475?w=400&q=60",
                        "Politics": "https://images.unsplash.com/photo-1529107386315-e1a2ed48a620?w=400&q=60",
                        "Business": "https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?w=400&q=60",
                        "Science": "https://images.unsplash.com/photo-1446776811953-b23d57bd21aa?w=400&q=60",
                        "Health": "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?w=400&q=60",
                        "Sports": "https://images.unsplash.com/photo-1461896836934-ffe607ba8211?w=400&q=60",
                        "Entertainment": "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=400&q=60",
                        "Environment": "https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=400&q=60",
                        "World": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=400&q=60",
                        "Education": "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?w=400&q=60",
                    }
                    image_url = placeholders.get(
                        category, "https://images.unsplash.com/photo-1504711434969-e33886168f5c?w=400&q=60")

                summary = summarize_article(
                    description) if description else title

                articles.append({
                    "id": get_article_id(link),
                    "title": title,
                    "source": source_name,
                    "category": category,
                    "confidence": confidence,
                    "url": link,
                    "summary": summary,
                    "image": image_url,
                    "date": pub_date,
                    "timestamp": time.time()
                })
            except Exception as e:
                logger.debug(f"Error parsing entry from {source_name}: {e}")
                continue
    except Exception as e:
        logger.warning(f"Failed to scrape {source_name} ({feed_url}): {e}")
    return articles


def scrape_all_news():
    """Scrape all news sources concurrently"""
    global news_cache
    if news_cache["is_scraping"]:
        return

    news_cache["is_scraping"] = True
    logger.info("Starting news scrape...")

    all_articles = []
    seen_ids = set()

    threads = []
    results = []
    lock = threading.Lock()

    def scrape_and_collect(name, url):
        arts = scrape_rss_feed(name, url)
        with lock:
            results.extend(arts)

    for name, url in RSS_FEEDS.items():
        t = threading.Thread(target=scrape_and_collect, args=(name, url))
        threads.append(t)
        t.start()

    for t in threads:
        t.join(timeout=15)

    # Deduplicate
    for article in results:
        if article["id"] not in seen_ids:
            seen_ids.add(article["id"])
            all_articles.append(article)

    # Sort by timestamp
    all_articles.sort(key=lambda x: x.get("timestamp", 0), reverse=True)

    # Update stats
    category_counts = {}
    for a in all_articles:
        cat = a["category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1

    sources_found = len(set(a["source"] for a in all_articles))

    news_cache["articles"] = all_articles
    news_cache["last_updated"] = datetime.now().strftime("%b %d, %Y %H:%M:%S")
    news_cache["is_scraping"] = False
    news_cache["stats"] = {
        "total": len(all_articles),
        "sources": sources_found,
        "categories": category_counts
    }

    logger.info(
        f"Scraping complete. {len(all_articles)} articles from {sources_found} sources.")

# ─── Background auto-refresh every 15 minutes ────────────────────────────────


def auto_refresh():
    while True:
        scrape_all_news()
        time.sleep(900)  # 15 minutes


threading.Thread(target=auto_refresh, daemon=True).start()

# ─── Routes ──────────────────────────────────────────────────────────────────


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/news')
def get_news():
    category = request.args.get('category', 'all')
    source = request.args.get('source', 'all')
    search = request.args.get('search', '').lower()
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 20))

    articles = news_cache["articles"]

    if category != 'all':
        articles = [a for a in articles if a['category'].lower() ==
                    category.lower()]
    if source != 'all':
        articles = [a for a in articles if a['source'].lower() ==
                    source.lower()]
    if search:
        articles = [a for a in articles if search in a['title'].lower(
        ) or search in a['summary'].lower()]

    total = len(articles)
    start = (page - 1) * per_page
    end = start + per_page
    paginated = articles[start:end]

    return jsonify({
        "articles": paginated,
        "total": total,
        "page": page,
        "pages": (total + per_page - 1) // per_page,
        "last_updated": news_cache["last_updated"],
        "is_scraping": news_cache["is_scraping"],
        "stats": news_cache["stats"]
    })


@app.route('/api/refresh', methods=['POST'])
def refresh_news():
    if not news_cache["is_scraping"]:
        threading.Thread(target=scrape_all_news, daemon=True).start()
    return jsonify({"status": "refreshing", "is_scraping": True})


@app.route('/api/stats')
def get_stats():
    return jsonify({
        "stats": news_cache["stats"],
        "last_updated": news_cache["last_updated"],
        "is_scraping": news_cache["is_scraping"],
        "model_loaded": classifier is not None,
        "summarizer_loaded": summarizer is not None,
        "sources_count": len(RSS_FEEDS)
    })


@app.route('/api/sources')
def get_sources():
    sources = list(set(a["source"] for a in news_cache["articles"]))
    return jsonify({"sources": sorted(sources)})


if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
