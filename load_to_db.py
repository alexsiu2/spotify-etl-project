import duckdb

DB_FILE = "warehouse.duckdb"
CSV_FILE = "liked_songs.csv"


def load():
    con = duckdb.connect(DB_FILE)
    con.execute("""
        CREATE OR REPLACE TABLE liked_songs AS
        SELECT
            track_id,
            track_name,
            artist_id,
            artist_name,
            album_name,
            release_date,
            added_at::TIMESTAMPTZ AS added_at,
            popularity::INTEGER AS popularity,
            explicit::BOOLEAN AS explicit
        FROM read_csv_auto(?)
    """, [CSV_FILE])
    count = con.execute("SELECT COUNT(*) FROM liked_songs").fetchone()[0]
    print(f"Loaded {count} rows into {DB_FILE}")
    con.close()


if __name__ == "__main__":
    load()
