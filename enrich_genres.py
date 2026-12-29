# -*- coding: utf-8 -*-
# Job: Enrich music_filtered.csv với genre data từ maharshipandya/spotify-tracks-dataset
# Chạy SAU download_music.py, TRƯỚC clean_music.py
# Input:  music_filtered.csv (snake_case columns, không có track_genre)
# Output: music_enriched.csv (+ cột track_genre, pipe-separated genres; lyric_emotion, is_rap từ noelmurti)
#
# Genre match rate hiện ~9% — đây là giới hạn cấu trúc: dataset genre nguồn là
# sample cân bằng 125 genre (114k dòng, thiên nhạc phương Tây), overlap thấp
# với allowlist nghệ sĩ VN/K-pop/quốc tế đang lọc. Không phải bug.

import sys, io, re, unicodedata
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
from typing import cast
from datasets import load_dataset, Dataset

HF_DATASET = "maharshipandya/spotify-tracks-dataset"
GENRE_SEP  = "|"  # separator cho nhiều genre trong cùng 1 track

COL_ID, COL_NAME, COL_ARTISTS = "track_id", "track_name", "artists"


# ── Helpers normalize ─────────────────────────────────────────────────────────

_QUOTE_DASH = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})

def _canon(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s)).translate(_QUOTE_DASH)

def normalize_name(s: str) -> str:
    return _canon(s).lower().strip()

def normalize_artists_full(s: str) -> str:
    """Split theo ',' hoặc ';', lowercase, sort, rejoin '|'.
    Ví dụ: 'Lady Gaga, Bruno Mars' == 'Bruno Mars;Lady Gaga' → 'bruno mars|lady gaga'
    """
    parts = sorted([a.strip().lower() for a in re.split(r"[,;]", _canon(s)) if a.strip()])
    return "|".join(parts)

def first_artist(s: str) -> str:
    parts = [a.strip().lower() for a in re.split(r"[,;]", _canon(s)) if a.strip()]
    return parts[0] if parts else ""


# ── Bước 1: Load music_filtered.csv ───────────────────────────────────────────

print("[1/5] Loading music_filtered.csv ...")
df = pd.read_csv("music_filtered.csv")
rows_read = len(df)
print(f"  Rows: {rows_read}")
print(f"  Tracks có {COL_ID}: {df[COL_ID].notna().sum()}")


# ── Bước 2: Load HuggingFace genre source ────────────────────────────────────

print(f"\n[2/5] Loading {HF_DATASET} ...")
src: pd.DataFrame = cast(pd.DataFrame,
    cast(Dataset, load_dataset(HF_DATASET)["train"]).to_pandas())  # type: ignore
print(f"  Rows (multi-genre): {len(src):,}")
print(f"  Unique genres: {src['track_genre'].nunique()}")
print(f"  Unique track_ids: {src['track_id'].nunique():,}")

# Strip prefix 'spotify:track:' nếu có
src["track_id"] = src["track_id"].str.replace("spotify:track:", "", regex=False)


# ── Bước 3: Build lookup tables ───────────────────────────────────────────────

print("\n[3/5] Building genre lookup tables ...")

# Lookup A: track_id → pipe-joined genres
id_to_genres: dict[str, str] = (
    src.groupby("track_id")["track_genre"]
       .apply(lambda g: GENRE_SEP.join(sorted(set(g.dropna()))))
       .to_dict()
)
print(f"  Lookup A (track_id): {len(id_to_genres):,} entries")

# Lookup B: (norm_name, norm_artists_full) → genres
src["_norm_name"]    = src["track_name"].fillna("").apply(normalize_name)
src["_norm_artists"] = src["artists"].fillna("").apply(normalize_artists_full)
name_full_to_genres: dict[tuple[str, str], str] = (
    src.groupby(["_norm_name", "_norm_artists"])["track_genre"]
       .apply(lambda g: GENRE_SEP.join(sorted(set(g.dropna()))))
       .to_dict()
)
print(f"  Lookup B (name + full artists): {len(name_full_to_genres):,} entries")

# Lookup C: (norm_name, first_artist) → genres
src["_first_artist"] = src["artists"].fillna("").apply(first_artist)
name_first_to_genres: dict[tuple[str, str], str] = (
    src.groupby(["_norm_name", "_first_artist"])["track_genre"]
       .apply(lambda g: GENRE_SEP.join(sorted(set(g.dropna()))))
       .to_dict()
)
print(f"  Lookup C (name + first artist): {len(name_first_to_genres):,} entries")


# ── Bước 4: Match genres theo 3 tầng ─────────────────────────────────────────

print("\n[4/5] Matching genres ...")

def lookup_genre(row: pd.Series) -> str | None:
    # Tier 1: exact track_id
    tid = row[COL_ID]
    if pd.notna(tid) and str(tid).strip():
        genre = id_to_genres.get(str(tid).strip())
        if genre:
            return genre

    # Tier 2: normalized (track_name, full_artists)
    norm_name    = normalize_name(row[COL_NAME])
    norm_artists = normalize_artists_full(row[COL_ARTISTS])
    genre = name_full_to_genres.get((norm_name, norm_artists))
    if genre:
        return genre

    # Tier 3: normalized (track_name, first_artist)
    norm_first = first_artist(row[COL_ARTISTS])
    return name_first_to_genres.get((norm_name, norm_first))

df["track_genre"] = df.apply(lookup_genre, axis=1)


# ── Bước 5: Nhãn cảm xúc theo lời + nghệ sĩ rap, từ noelmurti ─────────────────
# download_music.py bỏ 2 cột này. clean_music.py dùng chúng để đánh dấu bài không hợp nhật ký buồn (sadUnfit).

LYRICS_DATASET = "noelmurti/spotify_data"
print(f"\n[5/5] Loading {LYRICS_DATASET} (nhãn lời, thể loại) ...")
lyr = cast(pd.DataFrame, cast(Dataset, load_dataset(LYRICS_DATASET)["train"])
           .select_columns(["song", "Artist(s)", "emotion", "Genre"]).to_pandas())
lyr.columns = [COL_NAME, COL_ARTISTS, "lyric_emotion", "genre"]
lyr["_first"] = lyr[COL_ARTISTS].fillna("").map(first_artist)

# Thể loại chỉ dùng ở mức nghệ sĩ: "hip hop" đứng một mình là giá trị điền mặc định của nguồn
# (có ở cả Elton John, Ludovico Einaudi), nên bỏ qua. Nghệ sĩ rap = bộ nhãn hay gặp nhất có từ 2 nhãn rap khác nhau.
RAP_TAGS = {"hip hop", "rap", "trap", "drill", "grime", "gangsta rap"}
NOT_RAP = {"jin"}   # nguồn có một rapper trùng tên với Jin (BTS)
tagged = lyr[lyr["genre"].notna() & (lyr["genre"] != "hip hop")]
top_tags = tagged.groupby("_first")["genre"].agg(lambda g: g.value_counts().index[0])
rap_artists = {
    artist for artist, tags in top_tags.items()
    if len({t.strip().lower().replace("-", " ") for t in tags.split(",")} & RAP_TAGS) >= 2
} - NOT_RAP
df["is_rap"] = [
    any(a in rap_artists for a in normalize_artists_full(artists).split("|")) for artists in df[COL_ARTISTS]
]
print(f"  Bài có nghệ sĩ rap: {df['is_rap'].sum():,}")

lyr = lyr[lyr["_first"].isin(set(df[COL_ARTISTS].map(first_artist)))].copy()
lyr["_name"] = lyr[COL_NAME].fillna("").map(normalize_name)
lyr["_full"] = lyr[COL_ARTISTS].fillna("").map(normalize_artists_full)

def only_value(s: pd.Series) -> object:
    """Giá trị duy nhất của nhóm; các bản ghi khác nhãn nhau -> None."""
    values = s.dropna().unique()
    return values[0] if len(values) == 1 else None

# Tầng 1: đúng dòng của noelmurti; tầng 2, 3: tên + nghệ sĩ chuẩn hoá như genre ở trên, cho bài của các nguồn khác.
exact = lyr.drop_duplicates([COL_NAME, COL_ARTISTS]).set_index([COL_NAME, COL_ARTISTS])["lyric_emotion"].to_dict()
by_full = lyr.groupby(["_name", "_full"])["lyric_emotion"].agg(only_value).to_dict()
by_first = lyr.groupby(["_name", "_first"])["lyric_emotion"].agg(only_value).to_dict()

def lookup_emotion(row: pd.Series) -> object:
    if row["source"] == "noelmurti":
        return exact.get((row[COL_NAME], row[COL_ARTISTS]))
    name = normalize_name(row[COL_NAME])
    return (by_full.get((name, normalize_artists_full(row[COL_ARTISTS])))
            or by_first.get((name, first_artist(row[COL_ARTISTS]))))

df["lyric_emotion"] = df.apply(lookup_emotion, axis=1)
print(f"  Bài có nhãn lời: {df['lyric_emotion'].notna().sum():,} / {len(df):,}")


# ── Report ────────────────────────────────────────────────────────────────────

total     = len(df)
matched   = df["track_genre"].notna().sum()
unmatched = total - matched

print(f"\n  Kết quả:")
print(f"    Tổng tracks:     {total:,}")
print(f"    Matched:         {matched:,} ({matched/total*100:.1f}%)")
print(f"    Unmatched (NULL):{unmatched:,} ({unmatched/total*100:.1f}%)")
if matched / total < 0.15:
    print("    CẢNH BÁO: match rate thấp — giới hạn overlap dataset genre, không phải bug.")

genre_counts: dict[str, int] = {}
for genres_str in df["track_genre"].dropna():
    for g in str(genres_str).split(GENRE_SEP):
        genre_counts[g] = genre_counts.get(g, 0) + 1

top_genres = sorted(genre_counts.items(), key=lambda x: -x[1])[:15]
print("\n  Top 15 genres được assign:")
for g, c in top_genres:
    print(f"    {g}: {c}")

assert "track_genre" in df.columns
assert len(df) == rows_read
assert matched > 0
assert df.loc[df["source"] == "noelmurti", "lyric_emotion"].notna().mean() > 0.99

df.to_csv("music_enriched.csv", index=False, encoding="utf-8-sig")
print(f"\nĐã lưu music_enriched.csv ({len(df)} tracks, đã thêm track_genre, lyric_emotion, is_rap)")
