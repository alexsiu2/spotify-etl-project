import os
import time
import requests
import duckdb
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("LASTFM_API_KEY")
BASE_URL = "https://ws.audioscrobbler.com/2.0/"
DB_FILE = "warehouse.duckdb"
RATE_LIMIT_DELAY = 0.25


def fetch_track_tags(artist, track):
    resp = requests.get(BASE_URL, params={
        "method": "track.getTopTags",
        "artist": artist,
        "track": track,
        "api_key": API_KEY,
        "format": "json",
        "autocorrect": 1,
    })
    data = resp.json()
    tags = data.get("toptags", {}).get("tag", [])
    return [t["name"].lower() for t in tags if int(t.get("count", 0)) >= 10]


def fetch_artist_tags(artist):
    resp = requests.get(BASE_URL, params={
        "method": "artist.getTopTags",
        "artist": artist,
        "api_key": API_KEY,
        "format": "json",
        "autocorrect": 1,
    })
    data = resp.json()
    tags = data.get("toptags", {}).get("tag", [])
    return [t["name"].lower() for t in tags if int(t.get("count", 0)) >= 10]


def enrich():
    con = duckdb.connect(DB_FILE)

    con.execute("""
        CREATE TABLE IF NOT EXISTS track_tags (
            track_id     VARCHAR PRIMARY KEY,
            track_tags   VARCHAR,
            artist_tags  VARCHAR
        )
    """)

    already_done = {
        r[0] for r in con.execute("SELECT track_id FROM track_tags").fetchall()
    }

    rows = con.execute("""
        SELECT track_id, artist_name, track_name
        FROM liked_songs
        WHERE track_id NOT IN (SELECT track_id FROM track_tags)
        ORDER BY added_at DESC
    """).fetchall()

    print(f"Enriching {len(rows)} tracks (skipping {len(already_done)} already done)...")

    for i, (track_id, artist, track) in enumerate(rows, 1):
        try:
            t_tags = fetch_track_tags(artist, track)
            time.sleep(RATE_LIMIT_DELAY)
            a_tags = fetch_artist_tags(artist)
            time.sleep(RATE_LIMIT_DELAY)
        except Exception as e:
            print(f"  [{i}/{len(rows)}] ERROR {artist} - {track}: {e}")
            t_tags, a_tags = [], []

        con.execute(
            "INSERT INTO track_tags VALUES (?, ?, ?)",
            [track_id, "|".join(t_tags), "|".join(a_tags)]
        )

        if i % 50 == 0:
            print(f"  {i}/{len(rows)}")

    print(f"\nDone. {len(rows)} tracks enriched.")
    con.close()


if __name__ == "__main__":
    enrich()
