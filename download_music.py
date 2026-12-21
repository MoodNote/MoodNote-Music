# -*- coding: utf-8 -*-
# Job: Stream 3 HuggingFace datasets, lọc theo allowlist nghệ sĩ (vn_artists.json +
# intl_artists.json) NGAY khi đọc từng dòng, normalize schema, dedup, merge → music_filtered.csv
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import re, json
import pandas as pd
from typing import cast
from datasets import load_dataset, IterableDataset

SCHEMA = [
    "track_id", "track_name", "artists", "album_name",
    "popularity", "explicit", "duration_ms",
    "danceability", "energy", "key", "mode", "loudness",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo",
    "lyrics", "source",
]

# ── Chuẩn hoá key / mode về dạng Spotify: key 0–11 (C = 0), mode 1 = major, 0 = minor ──
_PITCH = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
          "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}

def parse_pitch(s):
    """'D' / 'A#' / 'A♯/B♭' / 'Bb' -> 0–11; không đọc được -> None."""
    if s is None:
        return None
    t = str(s).strip().split("/")[0].replace("♯", "#").replace("♭", "b").strip()
    return _PITCH.get(t.upper()) if t else None

def parse_key_mode_noelmurti(s):
    """Nguồn 2 gộp key và mode trong 1 chuỗi: 'D min', 'A# min', 'A Maj' -> (key, mode)."""
    if s is None:
        return (None, None)
    parts = str(s).strip().split()
    if len(parts) != 2:
        return (None, None)
    m = {"maj": 1, "min": 0}.get(parts[1].lower())
    return (parse_pitch(parts[0]), m)

def parse_mode_abhiramag(s):
    """Nguồn 3: 'major scale' -> 1, 'minor scale' -> 0."""
    t = str(s).strip().lower() if s is not None else ""
    return 1 if t.startswith("major") else 0 if t.startswith("minor") else None

def pad_schema(df: pd.DataFrame) -> pd.DataFrame:
    for col in SCHEMA:
        if col not in df.columns:
            df[col] = None
    return df[SCHEMA].copy()

# ── Allowlist nghệ sĩ (dùng để lọc từng dòng ngay lúc stream, tránh tải hết dataset) ──
def split_artists(s: str) -> list[str]:
    return [a.strip() for a in re.split(r"[,;]", str(s)) if a.strip()]

with open("vn_artists.json", encoding="utf-8") as f:
    target: set[str] = set(json.load(f))
with open("intl_artists.json", encoding="utf-8") as f:
    target.update(json.load(f))
# Nghệ sĩ nhạc không lời (piano, lo-fi, ambient, nhạc phim): để "Học" / "Chuẩn bị ngủ" của lớp ngữ cảnh có bài phù hợp.
# Lọc cả ở 3 nguồn chính lẫn nguồn 4 (maharshipandya). Tên phải đúng như trên Spotify và không chứa dấu phẩy.
with open("instrumental_artists.json", encoding="utf-8") as f:
    instrumental: set[str] = set(json.load(f))
target.update(instrumental)
print(f"Target artists: {len(target)} (nhạc không lời: {len(instrumental)})")

def has_target(artist_str: str) -> bool:
    return any(a in target for a in split_artists(str(artist_str)))

def stream_filtered_rows(dataset_name: str, artist_col: str) -> list[dict]:
    stream = cast(IterableDataset, load_dataset(dataset_name, streaming=True)["train"])
    filtered = stream.filter(lambda ex: has_target(ex.get(artist_col, "")))
    return list(filtered)

# ── Nguồn 1: VictorHu0602/spotifymusic_73countries ───────────────────────────
print("[1/3] VictorHu0602/spotifymusic_73countries ...")
rows1 = stream_filtered_rows("VictorHu0602/spotifymusic_73countries", "artists")
ds1 = pd.DataFrame(rows1)
print(f"  Sau filter allowlist: {len(ds1)}")

ds1 = ds1.sort_values("popularity", ascending=False).drop_duplicates("spotify_id")
ds1 = ds1.rename(columns={"spotify_id": "track_id", "name": "track_name", "is_explicit": "explicit"})
ds1["source"] = "victorhu"          # key 0–11, mode 0/1, tempo BPM, loudness dB (chuẩn Spotify)
df1 = pad_schema(ds1)
print(f"  Sau dedup: {len(df1)}")

# ── Nguồn 2: noelmurti/spotify_data ──────────────────────────────────────────
print("\n[2/3] noelmurti/spotify_data ...")
rows2 = stream_filtered_rows("noelmurti/spotify_data", "Artist(s)")
ds2 = pd.DataFrame(rows2)
print(f"  Sau filter allowlist: {len(ds2)}")

def parse_duration(s: str):
    try:
        parts: list[str] = str(s).split(":")
        if len(parts) == 2:
            return (int(parts[0]) * 60 + int(parts[1])) * 1000
        if len(parts) == 3:
            return (int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])) * 1000
    except Exception:
        pass
    return None

ds2 = ds2.rename(columns={
    "Artist(s)": "artists", "song": "track_name", "text": "lyrics",
    "Album": "album_name", "Popularity": "popularity", "Explicit": "explicit",
    "Key": "key", "Tempo": "tempo", "Loudness (db)": "loudness",
    "Energy": "energy", "Danceability": "danceability", "Positiveness": "valence",
    "Speechiness": "speechiness", "Liveness": "liveness",
    "Acousticness": "acousticness", "Instrumentalness": "instrumentalness",
})
ds2["track_id"]    = None
ds2["source"]      = "noelmurti"    # feature 0–100, tempo/loudness đã chuẩn hoá sẵn 0–1
_km = [parse_key_mode_noelmurti(v) for v in ds2["key"]] if "key" in ds2.columns else []
ds2["key"]  = [k for k, _ in _km] if _km else None
ds2["mode"] = [m for _, m in _km] if _km else None
ds2["duration_ms"] = ds2["Length"].apply(parse_duration) if "Length" in ds2.columns else None
ds2 = ds2.drop_duplicates(["track_name", "artists"])
df2 = pad_schema(ds2)
print(f"  Sau dedup: {len(df2)}")

# ── Nguồn 3: abhiramag/spotify-data-960k ─────────────────────────────────────
print("\n[3/3] abhiramag/spotify-data-960k ...")
rows3 = stream_filtered_rows("abhiramag/spotify-data-960k", "artists")
ds3 = pd.DataFrame(rows3)
print(f"  Sau filter allowlist: {len(ds3)}")

ds3 = ds3.rename(columns={"name": "track_name"})
ds3["track_id"]    = None
ds3["source"]      = "abhiramag"    # key là chuỗi ('D', 'A♯/B♭'), mode là 'major scale'/'minor scale'
ds3["key"]         = ds3["key"].apply(parse_pitch) if "key" in ds3.columns else None
ds3["mode"]        = ds3["mode"].apply(parse_mode_abhiramag) if "mode" in ds3.columns else None
ds3["explicit"]    = None
ds3["popularity"]  = None
ds3["duration_ms"] = pd.to_numeric(ds3["duration"], errors="coerce") * 1000 if "duration" in ds3.columns else None
ds3 = ds3.drop_duplicates(["track_name", "artists"])
df3 = pad_schema(ds3)
print(f"  Sau dedup: {len(df3)}")

# ── Nguồn 4: maharshipandya/spotify-tracks-dataset, CHỈ nghệ sĩ nhạc không lời ─
# 3 nguồn trên là dataset có lời (lyrics), gần như không có bài không lời.
# Dataset này có đủ cột chuẩn Spotify: track_id, mode, tempo (BPM), loudness (dB).
print("\n[4/4] maharshipandya/spotify-tracks-dataset (nghệ sĩ nhạc không lời) ...")
ds4 = cast(pd.DataFrame, load_dataset("maharshipandya/spotify-tracks-dataset")["train"].to_pandas())  # type: ignore
ds4 = ds4[ds4["artists"].fillna("").apply(lambda s: any(a in instrumental for a in split_artists(s)))].copy()
print(f"  Sau filter nghệ sĩ nhạc không lời: {len(ds4)}")
ds4["track_id"] = ds4["track_id"].str.replace("spotify:track:", "", regex=False)
ds4["artists"]  = ds4["artists"].fillna("").apply(lambda s: ", ".join(split_artists(s)))   # ';' -> ', ' như các nguồn khác
ds4 = ds4.sort_values("popularity", ascending=False).drop_duplicates("track_id")
ds4 = ds4.drop_duplicates(["track_name", "artists"])
ds4["source"] = "maharshipandya"
df4 = pad_schema(ds4)
print(f"  Sau dedup: {len(df4)}")

# ── Merge: nguồn 1 ưu tiên (có track_id), rồi 4 (có track_id), rồi 2, rồi 3 ──
print("\nMerge ...")
merged = pd.concat([df1, df4, df2, df3], ignore_index=True)

with_id    = merged[merged["track_id"].notna()].drop_duplicates("track_id")
without_id = merged[merged["track_id"].isna()]

used_keys = set(zip(with_id["track_name"].str.lower().fillna(""),
                    with_id["artists"].str.lower().fillna("")))
without_id = without_id[
    ~without_id.apply(lambda r: (str(r["track_name"]).lower(),
                                  str(r["artists"]).lower()) in used_keys, axis=1)
]

final = pd.concat([with_id, without_id], ignore_index=True)
final = final.drop_duplicates(["track_name", "artists"])

print(f"\nKết quả:")
print(f"  Nguồn 1: {len(df1)}  |  Nguồn 2: {len(df2)}  |  Nguồn 3: {len(df3)}  |  Nguồn 4: {len(df4)}")
print(f"  Sau merge & dedup: {len(final)}")
print(f"  Có lyrics: {final['lyrics'].notna().sum()}")
print(f"  Có mode:   {final['mode'].notna().sum()}")
print(final.groupby("source")["mode"].apply(lambda m: f"{m.notna().mean():.1%} có mode").to_string())

assert list(final.columns) == SCHEMA
assert len(final) > 0
assert final["track_id"].notna().sum() > 0
assert final.loc[final["track_id"].notna(), "track_id"].is_unique
assert final["artists"].apply(has_target).all()

final.to_csv("music_filtered.csv", index=False, encoding="utf-8-sig")
print(f"\nĐã lưu music_filtered.csv ({len(final)} tracks)")
