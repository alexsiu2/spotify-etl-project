import json
import numpy as np
import pandas as pd
import duckdb
from collections import Counter

DB_FILE = "warehouse.duckdb"
OUTPUT_FILE = "timeline.html"

MACRO_GENRE_KEYWORDS = {
    'hiphop':     ['hip hop', 'rap', 'hip-hop', 'southern hip hop', 'hardcore hip hop'],
    'trap':       ['trap', 'drill', 'plugg', 'cloud rap', 'phonk', 'rage', 'dark trap'],
    'rnb':        ['r&b', 'soul', 'contemporary r&b', 'alternative r&b', 'neo soul',
                   'trap soul', 'r&b/soul'],
    'electronic': ['edm', 'house', 'electronic', 'electro', 'trance', 'dubstep', 'future bass',
                   'progressive house', 'melodic dubstep', 'melodic bass', 'bass music',
                   'drum and bass', 'chillstep', 'electro house'],
    'rock_indie': ['rock', 'indie', 'alternative rock', 'post-punk', 'shoegaze', 'dream pop',
                   'indie pop', 'indie rock', 'soft rock', 'pop rock', 'new wave'],
    'pop':        ['pop', 'dance-pop', 'synth-pop', 'electropop', 'pop rap', 'teen pop'],
    'emo_alt':    ['emo', 'emo rap', 'bedroom pop', 'lo-fi', 'ambient', 'chillwave',
                   'post-rock', 'sad', 'melancholy', 'melancholic', 'gothic'],
}
GENRE_KEYS = list(MACRO_GENRE_KEYWORDS.keys())

MOOD_COLORS = {
    'high_energy': {'bg': '#1a1a2e', 'accent': '#e94560'},
    'happy':       {'bg': '#0d1f0d', 'accent': '#4caf50'},
    'mellow':      {'bg': '#0d1a2e', 'accent': '#5c9bd6'},
    'aggressive':  {'bg': '#2a0d0d', 'accent': '#ff6b35'},
    'melancholic': {'bg': '#1a0d2e', 'accent': '#9c89cc'},
    'mixed':       {'bg': '#1a1a1a', 'accent': '#888888'},
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data():
    con = duckdb.connect(DB_FILE, read_only=True)
    df = con.execute("""
        SELECT ls.track_id, ls.track_name, ls.artist_name, ls.album_name,
               ls.added_at::DATE AS added_date, ls.explicit,
               tt.artist_tags, tm.primary_mood, tm.energy_score
        FROM liked_songs ls
        LEFT JOIN track_tags tt ON ls.track_id = tt.track_id
        LEFT JOIN track_mood  tm ON ls.track_id = tm.track_id
        ORDER BY ls.added_at
    """).df()
    con.close()
    df['added_date'] = pd.to_datetime(df['added_date'])
    return df


# ── Genre vector: binary presence per bucket (no normalization) ───────────────

def genre_vector(tags_str):
    """Returns a binary vector: 1 if any tag from that bucket is present."""
    if not tags_str:
        return np.zeros(len(GENRE_KEYS))
    tags = [t.lower().strip() for t in tags_str.split('|') if t]
    vec = np.zeros(len(GENRE_KEYS))
    for i, key in enumerate(GENRE_KEYS):
        for kw in MACRO_GENRE_KEYWORDS[key]:
            if any(kw in tag or tag == kw for tag in tags):
                vec[i] = 1.0
                break
    return vec


# ── Monthly feature matrix ────────────────────────────────────────────────────

def build_monthly_features(df):
    df = df.copy()
    df['month'] = df['added_date'].dt.to_period('M')
    months = sorted(df['month'].unique())

    feature_rows = []
    month_dfs = []

    for month in months:
        mdf = df[df['month'] == month]
        n = len(mdf)
        weight = 0.3 if n < 5 else 1.0

        genre_vecs = np.array([genre_vector(t) for t in mdf['artist_tags']])
        # genre_means: fraction of tracks in this month that have each genre bucket
        genre_means = genre_vecs.mean(axis=0)

        avg_energy = mdf['energy_score'].dropna().mean()
        avg_energy = float(avg_energy) if pd.notna(avg_energy) else 0.5
        explicit_ratio = float(mdf['explicit'].mean())

        feature = np.concatenate([genre_means, [avg_energy, explicit_ratio, weight]])
        feature_rows.append(feature)
        month_dfs.append(mdf)

    return months, np.array(feature_rows), month_dfs


# ── Change-point detection (greedy binary segmentation, pure numpy) ───────────

def detect_changepoints(matrix, min_months=3, max_periods=13, penalty=0.08):
    n = len(matrix)
    feat = matrix[:, :-1].copy()  # exclude weight column
    weights = matrix[:, -1]

    # Normalize per-feature to 0–1 range
    col_range = feat.max(axis=0) - feat.min(axis=0)
    feat_norm = feat / (col_range + 1e-9)
    feat_w = feat_norm * weights[:, None]

    def seg_cost(a, b):
        seg = feat_w[a:b]
        if len(seg) == 0:
            return 0.0
        return float(np.sum((seg - seg.mean(axis=0)) ** 2))

    segments = [(0, n)]
    changepoints = []

    while len(changepoints) < max_periods - 1:
        best_gain = penalty
        best_split = None
        best_seg = None

        for (s, e) in segments:
            if e - s < 2 * min_months:
                continue
            cost_full = seg_cost(s, e)
            for split in range(s + min_months, e - min_months + 1):
                gain = cost_full - seg_cost(s, split) - seg_cost(split, e)
                if gain > best_gain:
                    best_gain = gain
                    best_split = split
                    best_seg = (s, e)

        if best_split is None:
            break
        changepoints.append(best_split)
        segments.remove(best_seg)
        segments += [(best_seg[0], best_split), (best_split, best_seg[1])]

    return sorted(changepoints)


# ── Period analysis ───────────────────────────────────────────────────────────

def analyze_period(period_df):
    n = len(period_df)
    genre_vecs = np.array([genre_vector(t) for t in period_df['artist_tags']])
    # genre proportions = fraction of tracks touching each bucket
    genres = {k: round(float(v), 3) for k, v in zip(GENRE_KEYS, genre_vecs.mean(axis=0))}

    mood_counts = period_df['primary_mood'].value_counts(dropna=True).to_dict()
    dominant_mood = max(mood_counts, key=mood_counts.get) if mood_counts else 'mixed'

    avg_energy = period_df['energy_score'].dropna().mean()
    avg_energy = float(avg_energy) if pd.notna(avg_energy) else 0.5
    explicit_pct = int(period_df['explicit'].mean() * 100)

    artist_counts = Counter(period_df['artist_name'])
    top_artists = [a for a, _ in artist_counts.most_common(5)]
    top_artist, top_count = artist_counts.most_common(1)[0]
    top_artist_pct = top_count / n

    return {
        'n': n,
        'genres': genres,
        'dominant_mood': dominant_mood,
        'avg_energy': avg_energy,
        'explicit_pct': explicit_pct,
        'top_artists': top_artists,
        'top_artist': top_artist,
        'top_artist_pct': top_artist_pct,
        '_artist_counts': dict(artist_counts),
    }


def generate_title(stats, global_genres, is_first=False, era_idx=0):
    g = stats['genres']
    n = stats['n']
    energy = stats['avg_energy']
    explicit = stats['explicit_pct']
    top_artist = stats['top_artist']
    top_pct = stats['top_artist_pct']
    top_artists = stats['top_artists']

    deviations = {
        k: g.get(k, 0) - global_genres.get(k, 0)
        for k in ['hiphop', 'trap', 'rnb', 'electronic', 'rock_indie', 'emo_alt']
    }
    top_deviant = max(deviations, key=deviations.get)

    # First era (very small sample — the very beginning)
    if is_first or n < 20:
        return "Where It All Began"

    # Single dominant artist
    if top_pct > 0.28:
        return f"{top_artist} Deep Dive"

    # Electronic surging + explicit dropping (check early — distinctive later signal)
    if deviations.get('electronic', 0) > 0.10 and g.get('electronic', 0) > 0.30:
        if explicit < 45:
            a1 = top_artists[0]
            return f"Electronic Shift — {a1} Era"
        return "EDM & Electronic Wave"

    # Hip-hop clearly dominant + high explicit (regardless of other genre noise)
    if g.get('hiphop', 0) > 0.55 and explicit > 65:
        if n > 200:
            return "The Hip-Hop Binge"
        return f"Hip-Hop & Trap Foundation"

    # Massive binge (high volume, eclectic)
    if n > 300:
        a1, a2 = top_artists[0], top_artists[1]
        return f"{a1} & {a2} — Eclectic Era"

    # Trap + explicit spike
    if g.get('trap', 0) > 0.38 and explicit > 62:
        if top_pct > 0.18:
            return f"{top_artist} & the Trap Run"
        return "Trap & Hip-Hop Heavy"

    # R&B rising above baseline with artist identity
    if deviations.get('rnb', 0) > 0.10 and g.get('rnb', 0) > 0.38:
        a1 = top_artists[0]
        a2 = top_artists[1] if len(top_artists) > 1 else ''
        return f"R&B Season — {a1} & {a2}"

    # Mild R&B tilt, introspective (energy lower, explicit drops)
    if deviations.get('rnb', 0) > 0.06 and energy < 0.68 and explicit < 55:
        return "Introspective R&B & Soul Phase"

    # Indie/rock emerging (only when hiphop is NOT strongly dominant)
    if (g.get('rock_indie', 0) > 0.24 and deviations.get('rock_indie', 0) > 0.05
            and g.get('hiphop', 0) < 0.55):
        a1 = top_artists[0]
        return f"Indie & Alt Phase — {a1} Era"

    # Two contrasting headliners (eclectic era)
    if len(top_artists) >= 2 and top_pct < 0.15:
        a1, a2 = top_artists[0], top_artists[1]
        return f"{a1} & {a2} Era"

    # Explicit notably low
    if explicit < 40:
        return f"Cleaner Sounds — {top_artist} Era"

    # Fallback: top deviant genre + top artist
    label_map = {
        'hiphop': 'Hip-Hop', 'trap': 'Trap', 'rnb': 'R&B',
        'electronic': 'Electronic', 'rock_indie': 'Indie', 'emo_alt': 'Alt'
    }
    return f"{label_map.get(top_deviant, top_deviant.title())} — {top_artist} Era"


def generate_description(stats, global_energy, global_explicit):
    g = stats['genres']
    sorted_g = sorted(g.items(), key=lambda x: x[1], reverse=True)
    top_genre, top_val = sorted_g[0]
    second_genre = sorted_g[1][0] if len(sorted_g) > 1 else top_genre

    label_map = {
        'hiphop': 'hip-hop', 'trap': 'trap/drill', 'rnb': 'R&B & soul', 'pop': 'pop',
        'electronic': 'electronic/EDM', 'rock_indie': 'indie & alt-rock', 'emo_alt': 'emo & alt'
    }
    top_label = label_map.get(top_genre, top_genre)
    second_label = label_map.get(second_genre, second_genre)
    n = stats['n']

    # Sentence 1 — who/what defined it
    if stats['top_artist_pct'] > 0.30:
        s1 = (f"{stats['top_artist']} defined this stretch, making up {int(stats['top_artist_pct']*100)}% "
              f"of your {n} songs. {top_label.title()} and {second_label} shaped the sound overall.")
    else:
        s1 = (f"Across {n} songs, {top_label} dominated ({int(top_val*100)}% of tracks), "
              f"with {second_label} as a consistent presence.")

    # Sentence 2 — energy & mood
    energy = stats['avg_energy']
    energy_word = "high-energy" if energy > 0.65 else "laid-back" if energy < 0.40 else "mid-tempo"
    if energy > global_energy + 0.10:
        energy_ctx = f"notably more intense than your {global_energy:.0%} average"
    elif energy < global_energy - 0.10:
        energy_ctx = f"a rare mellow stretch below your {global_energy:.0%} baseline"
    else:
        energy_ctx = "right in line with your usual listening energy"
    s2 = f"The feel was {energy_word} (avg energy {energy:.0%}) — {energy_ctx}."

    # Sentence 3 — most distinctive stat
    explicit = stats['explicit_pct']
    if explicit > global_explicit + 18:
        s3 = f"You leaned into explicit content heavily here — {explicit}% vs your {global_explicit}% overall."
    elif explicit < global_explicit - 18:
        s3 = f"Noticeably cleaner than usual: just {explicit}% explicit compared to your {global_explicit}% norm."
    elif stats['top_artist_pct'] > 0.22 and stats['top_artist_pct'] <= 0.30:
        others = ', '.join(stats['top_artists'][1:3])
        s3 = f"{stats['top_artist']} led the pack ({int(stats['top_artist_pct']*100)}% of songs), followed by {others}."
    elif n > 200:
        s3 = f"One of your highest-volume stretches — {n} songs added in a concentrated burst."
    else:
        top3 = ', '.join(stats['top_artists'][:3])
        s3 = f"Key artists this era: {top3}."

    return f"{s1} {s2} {s3}"


# ── Assemble period dict ──────────────────────────────────────────────────────

def build_period(period_df, period_idx, global_energy, global_explicit, global_genres):
    if len(period_df) == 0:
        return None

    stats = analyze_period(period_df)
    title = generate_title(stats, global_genres, is_first=(period_idx == 0), era_idx=period_idx)
    description = generate_description(stats, global_energy, global_explicit)

    start = period_df['added_date'].min()
    end = period_df['added_date'].max()

    songs = []
    for _, row in period_df.sort_values('added_date').iterrows():
        songs.append({
            'title':    row['track_name'],
            'artist':   row['artist_name'],
            'date':     str(row['added_date'].date()),
            'mood':     row['primary_mood'] if pd.notna(row['primary_mood']) else None,
            'explicit': bool(row['explicit']),
        })

    return {
        'id':           period_idx,
        'title':        title,
        'date_range':   f"{start.strftime('%b %Y')} – {end.strftime('%b %Y')}",
        'start_date':   str(start.date()),
        'end_date':     str(end.date()),
        'description':  description,
        'top_artists':  stats['top_artists'],
        'song_count':   stats['n'],
        'mood':         stats['dominant_mood'],
        'energy':       round(stats['avg_energy'], 2),
        'explicit_pct': stats['explicit_pct'],
        'genres':       stats['genres'],
        'songs':        songs,
    }


# ── HTML rendering ────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>My Music Journey</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: #0d0d0d; color: #e0e0e0;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}}
header {{
  text-align: center; padding: 60px 20px 50px;
  border-bottom: 1px solid #1a1a1a;
}}
header h1 {{ font-size: 2rem; color: #fff; letter-spacing: -0.5px; }}
header p  {{ color: #555; margin-top: 10px; font-size: 0.9rem; }}

.timeline {{
  position: relative; max-width: 1100px;
  margin: 0 auto; padding: 60px 20px 100px;
}}
.timeline::before {{
  content: ''; position: absolute;
  left: 50%; top: 0; bottom: 0;
  width: 2px; background: #1e1e1e;
  transform: translateX(-50%);
}}

.period {{
  position: relative; width: 43%; margin-bottom: 72px;
}}
.period.left  {{ left: 0; }}
.period.right {{ left: 57%; }}

/* Center-line dot */
.period::after {{
  content: ''; position: absolute; top: 26px;
  width: 12px; height: 12px; border-radius: 50%;
  background: var(--accent); border: 2px solid #0d0d0d;
  z-index: 1;
}}
.period.left::after  {{ right: -34px; }}
.period.right::after {{ left: -34px; }}

/* Date badge */
.date-badge {{
  position: absolute; top: 18px;
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.4px;
  color: #fff; background: var(--accent);
  padding: 4px 10px; border-radius: 4px; white-space: nowrap;
}}
.period.left  .date-badge {{ right: -146px; }}
.period.right .date-badge {{ left: -146px; }}

/* Card */
.card {{
  background: var(--card-bg);
  border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.05);
  overflow: hidden;
  transition: transform 0.15s, box-shadow 0.15s;
}}
.card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 30px rgba(0,0,0,0.5); }}
.period.left  .card {{ border-right: 3px solid var(--accent); }}
.period.right .card {{ border-left:  3px solid var(--accent); }}

.card-header {{ padding: 20px 20px 12px; cursor: pointer; }}
.card-header h3 {{ font-size: 1rem; font-weight: 700; color: #fff; margin-bottom: 8px; }}
.card-header .desc {{ font-size: 0.8rem; color: #999; line-height: 1.6; }}

.card-meta {{
  padding: 0 20px 12px;
  display: flex; flex-wrap: wrap; gap: 6px;
}}
.pill {{
  font-size: 0.68rem; padding: 3px 9px; border-radius: 20px;
  background: rgba(255,255,255,0.07); color: #bbb;
}}

.genre-bar {{
  padding: 0 20px 14px;
  display: flex; gap: 3px; height: 5px;
}}
.genre-seg {{
  border-radius: 2px; height: 100%;
  transition: opacity 0.2s;
}}

.toggle-btn {{
  display: inline-flex; align-items: center; gap: 6px;
  margin: 0 20px 16px; padding: 6px 14px;
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.1);
  border-radius: 6px; color: #aaa; font-size: 0.75rem;
  cursor: pointer; transition: background 0.15s; user-select: none;
}}
.toggle-btn:hover {{ background: rgba(255,255,255,0.12); }}

/* Song list */
.song-list {{
  display: none; border-top: 1px solid rgba(255,255,255,0.06);
  max-height: 380px; overflow-y: auto;
}}
.song-list.open {{ display: block; }}
.song-list::-webkit-scrollbar {{ width: 4px; }}
.song-list::-webkit-scrollbar-thumb {{ background: #333; border-radius: 2px; }}

.song-row {{
  display: flex; align-items: center; gap: 10px;
  padding: 8px 20px; font-size: 0.76rem;
  border-bottom: 1px solid rgba(255,255,255,0.03);
}}
.song-row:hover {{ background: rgba(255,255,255,0.04); }}
.mood-dot  {{ width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }}
.song-title  {{ flex: 1; color: #ddd; font-weight: 500; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }}
.song-artist {{ width: 130px; color: #666; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; flex-shrink: 0; }}
.song-date   {{ width: 76px; color: #444; flex-shrink: 0; font-size: 0.7rem; }}
.exp-badge   {{ font-size: 0.58rem; padding: 1px 4px; border-radius: 3px; background: #333; color: #888; flex-shrink: 0; }}

@media (max-width: 780px) {{
  .timeline::before {{ left: 18px; }}
  .period {{ width: 100%; left: 0 !important; padding-left: 44px; }}
  .period::after {{ left: 11px !important; right: auto !important; }}
  .date-badge {{ position: static !important; display: inline-block; margin-bottom: 10px; }}
  .song-artist, .song-date {{ display: none; }}
}}
</style>
</head>
<body>

<header>
  <h1>My Music Journey</h1>
  <p>{total_songs} songs &nbsp;·&nbsp; 8 years &nbsp;·&nbsp; {n_periods} eras — click any card to explore</p>
</header>

<div class="timeline" id="timeline"></div>

<script>
const MOOD_COLORS = {mood_colors_json};
const GENRE_COLORS = {{
  hiphop:'#6366f1', trap:'#a78bfa', rnb:'#f97316',
  electronic:'#06b6d4', rock_indie:'#84cc16', pop:'#ec4899', emo_alt:'#f59e0b'
}};
const DATA = {data_json};

function renderTimeline() {{
  const el = document.getElementById('timeline');
  DATA.periods.forEach((p, i) => {{
    const c = MOOD_COLORS[p.mood] || MOOD_COLORS.mixed;
    const side = i % 2 === 0 ? 'left' : 'right';

    // Genre bar segments
    const sortedG = Object.entries(p.genres).sort((a,b)=>b[1]-a[1]);
    const genreBar = sortedG.map(([k,v]) =>
      v > 0.05 ? `<div class="genre-seg" title="${{k}} ${{Math.round(v*100)}}%"
        style="flex:${{v}};background:${{GENRE_COLORS[k]||'#444'}};opacity:0.7"></div>` : ''
    ).join('');

    const pills = [
      `🎵 ${{p.song_count}} songs`,
      `⚡ ${{Math.round(p.energy*100)}}% energy`,
      `🔞 ${{p.explicit_pct}}% explicit`,
      ...p.top_artists.slice(0,3)
    ].map(t=>`<span class="pill">${{t}}</span>`).join('');

    const div = document.createElement('div');
    div.className = `period ${{side}}`;
    div.style.cssText = `--accent:${{c.accent}};--card-bg:${{c.bg}}`;
    div.innerHTML = `
      <div class="date-badge">${{p.date_range}}</div>
      <div class="card">
        <div class="card-header" onclick="toggle(${{p.id}})">
          <h3>${{p.title}}</h3>
          <div class="desc">${{p.description}}</div>
        </div>
        <div class="card-meta">${{pills}}</div>
        <div class="genre-bar">${{genreBar}}</div>
        <div class="toggle-btn" onclick="toggle(${{p.id}})" id="btn-${{p.id}}">
          ▾ &nbsp;Show ${{p.song_count}} songs
        </div>
        <div class="song-list" id="songs-${{p.id}}"></div>
      </div>`;
    el.appendChild(div);
  }});
}}

const MOOD_DOTS = {{
  high_energy:'#e94560',happy:'#4caf50',mellow:'#5c9bd6',
  aggressive:'#ff6b35',melancholic:'#9c89cc'
}};

function toggle(id) {{
  const list = document.getElementById('songs-'+id);
  const btn  = document.getElementById('btn-'+id);
  const open = list.classList.contains('open');
  if (!open && !list.dataset.rendered) {{
    const p = DATA.periods[id];
    list.innerHTML = p.songs.map(s=>`
      <div class="song-row">
        <div class="mood-dot" style="background:${{MOOD_DOTS[s.mood]||'#333'}}"></div>
        <span class="song-title">${{s.title}}</span>
        <span class="song-artist">${{s.artist}}</span>
        <span class="song-date">${{s.date}}</span>
        ${{s.explicit?'<span class="exp-badge">E</span>':''}}
      </div>`).join('');
    list.dataset.rendered='1';
  }}
  list.classList.toggle('open',!open);
  btn.innerHTML = open
    ? `▾ &nbsp;Show ${{DATA.periods[id].song_count}} songs`
    : '▴ &nbsp;Hide songs';
}}

renderTimeline();
</script>
</body>
</html>
"""


def render_html(periods, total_songs):
    return HTML_TEMPLATE.format(
        total_songs=total_songs,
        n_periods=len(periods),
        mood_colors_json=json.dumps(MOOD_COLORS),
        data_json=json.dumps({'periods': periods}, ensure_ascii=False),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = load_data()
    global_energy = float(df['energy_score'].dropna().mean())
    global_explicit = int(df['explicit'].mean() * 100)
    all_genre_vecs = np.array([genre_vector(t) for t in df['artist_tags']])
    global_genres = {k: float(v) for k, v in zip(GENRE_KEYS, all_genre_vecs.mean(axis=0))}
    print(f"  {len(df)} tracks | global energy {global_energy:.2f} | explicit {global_explicit}%")
    print(f"  Global genre avgs: " + "  ".join(f"{k}={v:.2f}" for k, v in sorted(global_genres.items(), key=lambda x: -x[1])))

    print("Building monthly features...")
    months, matrix, month_dfs = build_monthly_features(df)
    print(f"  {len(months)} months")

    print("Detecting change points...")
    boundaries = detect_changepoints(matrix, min_months=3, max_periods=13, penalty=0.08)
    print(f"  {len(boundaries)} boundaries → {len(boundaries)+1} raw segments")

    # Slice into period DataFrames
    boundary_indices = [0] + boundaries + [len(months)]
    raw_periods = []
    for i in range(len(boundary_indices) - 1):
        s, e = boundary_indices[i], boundary_indices[i + 1]
        period_df = pd.concat(month_dfs[s:e], ignore_index=True)
        raw_periods.append(period_df)

    # Merge tiny periods (< 25 songs) into adjacent period
    merged = []
    for pdf in raw_periods:
        if len(pdf) < 25 and merged:
            merged[-1] = pd.concat([merged[-1], pdf], ignore_index=True)
        else:
            merged.append(pdf)
    # One final pass for any trailing small period
    if len(merged) > 1 and len(merged[-1]) < 25:
        merged[-2] = pd.concat([merged[-2], merged[-1]], ignore_index=True)
        merged.pop()

    print(f"  After merging small periods: {len(merged)} eras\n")

    periods_data = []
    for i, pdf in enumerate(merged):
        period = build_period(pdf, i, global_energy, global_explicit, global_genres)
        if period:
            periods_data.append(period)
            print(f"  Era {i+1:2d}: {period['date_range']:28s} {period['song_count']:4d} songs  →  {period['title']}")

    print(f"\nWriting {OUTPUT_FILE}...")
    html = render_html(periods_data, len(df))
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Done — open {OUTPUT_FILE} in your browser.")


if __name__ == "__main__":
    main()
