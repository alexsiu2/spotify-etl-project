import duckdb

DB_FILE = "warehouse.duckdb"

# Genre tag → mood bucket mapping with weights
MOOD_BUCKETS = {
    "high_energy": [
        "trap", "edm", "house", "drum and bass", "drill", "hardstyle", "dubstep",
        "dance-pop", "electro", "techno", "trance", "jungle", "breakbeat",
        "club", "rave", "big room", "future bass", "melodic dubstep",
        "progressive house", "electro house", "bass music", "bounce",
    ],
    "mellow": [
        "lo-fi", "ambient", "chillwave", "acoustic", "slow jam", "neo soul",
        "chill", "downtempo", "trip hop", "dream pop", "soft rock",
        "bedroom pop", "indietronica", "nu jazz", "bossa nova", "jazz",
        "classical", "singer-songwriter", "folk", "slowcore",
    ],
    "aggressive": [
        "hardcore", "hard rap", "grime", "metal", "industrial", "drill",
        "death metal", "punk", "noise", "heavy metal", "thrash metal",
        "phonk", "dark trap",
    ],
    "happy": [
        "pop", "funk", "disco", "party", "dance", "upbeat", "bubblegum pop",
        "afrobeats", "dancehall", "reggaeton", "tropical house",
    ],
    "melancholic": [
        "emo", "sad", "melancholy", "shoegaze", "post-rock", "gothic",
        "dark wave", "sadcore", "black metal", "depressive", "atmospheric",
        "ethereal", "melancholic", "introspective",
    ],
}

# Energy score per bucket (0.0 = most mellow, 1.0 = most energetic)
BUCKET_ENERGY = {
    "high_energy": 0.9,
    "happy":       0.7,
    "aggressive":  0.8,
    "melancholic": 0.3,
    "mellow":      0.2,
}

# Niche score per bucket (rough proxy for mainstream vs underground)
# Higher = more niche/underground
BUCKET_NICHE = {
    "high_energy": 0.5,
    "happy":       0.2,
    "aggressive":  0.7,
    "melancholic": 0.6,
    "mellow":      0.5,
}


def score_track(tags: list[str]) -> tuple:
    if not tags:
        return None, None, None, None

    counts = {bucket: 0 for bucket in MOOD_BUCKETS}
    for tag in tags:
        tag_lower = tag.lower()
        for bucket, keywords in MOOD_BUCKETS.items():
            if any(kw in tag_lower or tag_lower in kw for kw in keywords):
                counts[bucket] += 1

    total_matches = sum(counts.values())
    if total_matches == 0:
        return None, None, None, None

    sorted_buckets = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    primary = sorted_buckets[0][0] if sorted_buckets[0][1] > 0 else None
    secondary = sorted_buckets[1][0] if len(sorted_buckets) > 1 and sorted_buckets[1][1] > 0 else None

    # Weighted energy score across all matching buckets
    energy = sum(BUCKET_ENERGY[b] * c for b, c in counts.items()) / total_matches
    niche = sum(BUCKET_NICHE[b] * c for b, c in counts.items()) / total_matches

    return primary, secondary, round(energy, 3), round(niche, 3)


def enrich():
    con = duckdb.connect(DB_FILE)

    con.execute("""
        CREATE TABLE IF NOT EXISTS track_mood (
            track_id       VARCHAR PRIMARY KEY,
            primary_mood   VARCHAR,
            secondary_mood VARCHAR,
            energy_score   FLOAT,
            niche_score    FLOAT
        )
    """)

    rows = con.execute("""
        SELECT t.track_id, tt.artist_tags, tt.track_tags
        FROM liked_songs t
        LEFT JOIN track_tags tt ON t.track_id = tt.track_id
        WHERE t.track_id NOT IN (SELECT track_id FROM track_mood)
    """).fetchall()

    print(f"Deriving mood for {len(rows)} tracks...")

    tagged, untagged = 0, 0
    for track_id, artist_tags, track_tags in rows:
        all_tags = []
        if artist_tags:
            all_tags += [t for t in artist_tags.split("|") if t]
        if track_tags:
            all_tags += [t for t in track_tags.split("|") if t]

        primary, secondary, energy, niche = score_track(all_tags)
        con.execute(
            "INSERT INTO track_mood VALUES (?, ?, ?, ?, ?)",
            [track_id, primary, secondary, energy, niche]
        )
        if primary:
            tagged += 1
        else:
            untagged += 1

    print(f"Done. {tagged} tracks with mood, {untagged} without.")
    print()
    print("Mood distribution:")
    for row in con.execute("""
        SELECT primary_mood, COUNT(*) as cnt
        FROM track_mood WHERE primary_mood IS NOT NULL
        GROUP BY 1 ORDER BY 2 DESC
    """).fetchall():
        print(f"  {row[1]:>4}  {row[0]}")

    con.close()


if __name__ == "__main__":
    enrich()
