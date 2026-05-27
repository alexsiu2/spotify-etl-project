import os
import ssl
import time
import certifi
import duckdb
import musicbrainzngs
from dotenv import load_dotenv

load_dotenv()

# Fix SSL cert verification on macOS
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

musicbrainzngs.set_useragent("song-data-warehouse", "0.1", "alexsiu225@gmail.com")

DB_FILE = "warehouse.duckdb"
RATE_DELAY = 1.1  # MusicBrainz allows 1 req/sec unauthenticated


def fetch_tags(artist, track):
    """Returns (recording_mbid, artist_mbid, track_tags, artist_tags)."""
    result = musicbrainzngs.search_recordings(recording=track, artist=artist, limit=1)
    recordings = result.get("recording-list", [])

    if not recordings:
        return None, None, [], []

    rec = recordings[0]
    recording_mbid = rec.get("id")
    track_tags = [t["name"] for t in rec.get("tag-list", [])]

    artist_mbid = None
    artist_tags = []
    credits = rec.get("artist-credit", [])
    if credits and isinstance(credits[0], dict) and "artist" in credits[0]:
        artist_mbid = credits[0]["artist"]["id"]
        time.sleep(RATE_DELAY)
        a_result = musicbrainzngs.get_artist_by_id(artist_mbid, includes=["tags"])
        artist_tags = [t["name"] for t in a_result["artist"].get("tag-list", [])]

    return recording_mbid, artist_mbid, track_tags, artist_tags


def enrich():
    con = duckdb.connect(DB_FILE)

    con.execute("""
        CREATE TABLE IF NOT EXISTS track_tags (
            track_id       VARCHAR PRIMARY KEY,
            recording_mbid VARCHAR,
            artist_mbid    VARCHAR,
            track_tags     VARCHAR,
            artist_tags    VARCHAR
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

    total = len(rows)
    skipped = len(already_done)
    print(f"Enriching {total} tracks via MusicBrainz (skipping {skipped} already done)...")
    if total == 0:
        print("Nothing to do.")
        con.close()
        return

    success, empty, failed = 0, 0, 0

    for i, (track_id, artist, track) in enumerate(rows, 1):
        try:
            rec_mbid, art_mbid, t_tags, a_tags = fetch_tags(artist, track)
            if t_tags or a_tags:
                success += 1
            else:
                empty += 1
            con.execute(
                "INSERT INTO track_tags VALUES (?, ?, ?, ?, ?)",
                [track_id, rec_mbid, art_mbid, "|".join(t_tags), "|".join(a_tags)]
            )
        except Exception as e:
            failed += 1
            # Still insert a row so we don't retry failures on resume
            con.execute(
                "INSERT INTO track_tags VALUES (?, ?, ?, ?, ?)",
                [track_id, None, None, "", ""]
            )
            print(f"  [{i}/{total}] ERROR: {artist} - {track}: {e}")

        if i % 50 == 0 or i == total:
            print(f"  {i}/{total}  (tagged: {success}, no tags: {empty}, errors: {failed})")

        time.sleep(RATE_DELAY)

    print(f"\nDone. {success} tagged, {empty} found but untagged, {failed} errors.")
    con.close()


if __name__ == "__main__":
    enrich()
