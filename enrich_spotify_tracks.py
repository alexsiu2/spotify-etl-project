import os
import time
import duckdb
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv

load_dotenv()

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=os.getenv("SPOTIFY_CLIENT_ID"),
    client_secret=os.getenv("SPOTIFY_CLIENT_SECRET"),
    redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI"),
    scope="user-library-read",
))

DB_FILE = "warehouse.duckdb"
RATE_DELAY = 0.1


def enrich():
    con = duckdb.connect(DB_FILE)

    con.execute("""
        CREATE TABLE IF NOT EXISTS track_metadata (
            track_id    VARCHAR PRIMARY KEY,
            popularity  INTEGER,
            duration_ms INTEGER
        )
    """)

    rows = con.execute("""
        SELECT track_id FROM liked_songs
        WHERE track_id NOT IN (SELECT track_id FROM track_metadata)
    """).fetchall()

    track_ids = [r[0] for r in rows]
    total = len(track_ids)
    done = con.execute("SELECT COUNT(*) FROM track_metadata").fetchone()[0]
    print(f"Fetching metadata for {total} tracks (skipping {done} already done)...")

    if total == 0:
        print("Nothing to do.")
        con.close()
        return

    success, failed = 0, 0

    for i in range(0, total, 50):
        batch = track_ids[i:i + 50]
        try:
            results = sp.tracks(batch)
            for track in results["tracks"]:
                if track:
                    con.execute(
                        "INSERT INTO track_metadata VALUES (?, ?, ?)",
                        [track["id"], track.get("popularity"), track.get("duration_ms")]
                    )
                    success += 1
                else:
                    for tid in batch:
                        con.execute("INSERT OR IGNORE INTO track_metadata VALUES (?, ?, ?)", [tid, None, None])
                    failed += 1
        except Exception as e:
            print(f"  ERROR batch {i//50 + 1}: {e}")
            for tid in batch:
                con.execute("INSERT OR IGNORE INTO track_metadata VALUES (?, ?, ?)", [tid, None, None])
            failed += len(batch)

        fetched = min(i + 50, total)
        print(f"  {fetched}/{total}")
        time.sleep(RATE_DELAY)

    # Backfill popularity into liked_songs
    con.execute("""
        UPDATE liked_songs
        SET popularity = tm.popularity
        FROM track_metadata tm
        WHERE liked_songs.track_id = tm.track_id
    """)

    print(f"\nDone. {success} fetched, {failed} failed.")
    pop_count = con.execute("SELECT COUNT(*) FROM track_metadata WHERE popularity IS NOT NULL").fetchone()[0]
    print(f"Tracks with popularity score: {pop_count}/{total + done}")
    con.close()


if __name__ == "__main__":
    enrich()
