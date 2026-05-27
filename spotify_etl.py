import os
import time
import csv
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv
from load_to_db import load

load_dotenv()

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=os.getenv("SPOTIFY_CLIENT_ID"),
    client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
    redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI"),
    scope="user-library-read",
))

OUTPUT_FILE = "liked_songs.csv"
RATE_LIMIT_DELAY = 0.1  # seconds between API calls


def get_all_liked_songs():
    items = []
    offset = 0
    limit = 50

    first = sp.current_user_saved_tracks(limit=1)
    total = first["total"]
    print(f"Fetching {total} liked songs...")

    while offset < total:
        batch = sp.current_user_saved_tracks(limit=limit, offset=offset)
        items.extend(batch["items"])
        offset += limit
        print(f"  {min(offset, total)}/{total}")
        time.sleep(RATE_LIMIT_DELAY)

    return items


def build_rows(items):
    rows = []
    for item in items:
        track = item.get("track")
        if not track or not track.get("id"):
            continue

        primary_artist = track["artists"][0]

        rows.append({
            "track_id": track["id"],
            "track_name": track["name"],
            "artist_id": primary_artist["id"],
            "artist_name": primary_artist["name"],
            "album_name": track["album"]["name"],
            "release_date": track["album"]["release_date"],
            "added_at": item["added_at"],
            "popularity": track.get("popularity"),
            "explicit": track.get("explicit"),
        })
    return rows


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {path}")


if __name__ == "__main__":
    items = get_all_liked_songs()

    rows = build_rows(items)
    save_csv(rows, OUTPUT_FILE)
    load()
