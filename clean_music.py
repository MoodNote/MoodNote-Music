# -*- coding: utf-8 -*-
# Job: Rename camelCase, ép dtype đúng, dedup, chọn cột, xuất music.csv/json/parquet
# Input:  music_enriched.csv
# Output: music.csv, music.json, music.parquet

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd

df = pd.read_csv("music_enriched.csv")
print(f"Rows ban đầu: {len(df)}")

# Rename cột về camelCase
RENAME = {
    "track_id":    "trackId",
    "track_name":  "trackName",
    "album_name":  "albumName",
    "explicit":    "isExplicit",
    "duration_ms": "durationMs",
    "track_genre": "trackGenre",
}
df = df.rename(columns=RENAME)

# File checkpoint cũ (trước khi download_music.py giữ mode/source) vẫn chạy được: thiếu cột thì để null.
for col in ("mode", "source", "lyric_emotion", "is_rap"):
    if col not in df.columns:
        df[col] = pd.NA

# Loại trang dịch lời (kiểu Genius: "... English Translation", "... Romanized"): không phải bài hát.
TRANSLATION_PAGE = r"(?i)\btranslations?\b|\bromaniz(?:ed|ation)\b"
is_translation = df["trackName"].fillna("").str.contains(TRANSLATION_PAGE, regex=True)
print(f"Loại trang dịch lời: {is_translation.sum()}")
df = df[~is_translation].copy()

# Deduplicate: cùng tên + artist, so trên dạng chuẩn hoá để bắt các bản chỉ khác chữ hoa/thường
# ("Take a Chance on Me" / "Take A Chance On Me") hoặc dấu phân cách nghệ sĩ giữa các nguồn
# ("The Weeknd, Daft Punk" / "The Weeknd;Daft Punk"). Bản được giữ: bản có trackId, rồi theo thứ tự nguồn
# của download_music.py (victorhu, maharshipandya, noelmurti, abhiramag), rồi popularity cao hơn.
import re, unicodedata

# Dấu nháy / ngoặc kép cong và gạch ngang dài đổi về dạng ASCII ("I’ll Be There" = "I'll Be There").
_PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})

def _norm_text(s: object) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).translate(_PUNCT)).strip().casefold()

def _norm_artists(s: object) -> str:
    parts = (_norm_text(a) for a in re.split(r"[,;]", str(s)))
    return "\x1f".join(sorted(p for p in parts if p))

SOURCE_ORDER = {"victorhu": 0, "maharshipandya": 1, "noelmurti": 2, "abhiramag": 3}
df["_dedup_key"] = df["trackName"].map(_norm_text) + "\x1e" + df["artists"].map(_norm_artists)
df["_has_id"] = df["trackId"].notna()
df["_src_rank"] = df["source"].map(SOURCE_ORDER).fillna(len(SOURCE_ORDER))
df["_pop"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(-1)
n_before = len(df)
df = (df.sort_values(["_has_id", "_src_rank", "_pop"], ascending=[False, True, False], kind="stable")
        .drop_duplicates("_dedup_key")
        .sort_index())
if "trackId" in df.columns:
    df = df[df["trackId"].isna() | ~df["trackId"].duplicated()]
dedup_keys = df["_dedup_key"]
df = df.drop(columns=["_dedup_key", "_has_id", "_src_rank", "_pop"])
print(f"Sau dedup name+artists (chuẩn hoá): {len(df)} (loại {n_before - len(df)})")

# ── Ép dtype ───────────────────────────────────────────────────────────────
# noelmurti ghi "Yes" / "No", các nguồn khác ghi True / False.
_TRUE  = {True, "True", "true", "1", 1, "Yes"}
_FALSE = {False, "False", "false", "0", 0, "No"}

def to_bool(v: object) -> bool | pd.NA:
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    return pd.NA

_has_explicit = df["isExplicit"].notna()
df["isExplicit"] = df["isExplicit"].apply(to_bool).astype("boolean")
# Giá trị lạ không được âm thầm thành null: backend coi null là không explicit.
assert df.loc[_has_explicit, "isExplicit"].notna().all()

for col in ("popularity", "durationMs", "key", "mode"):
    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]
for col in AUDIO_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Bài không hợp nhật ký buồn: lời vui / yêu đời / bất ngờ, hoặc có nghệ sĩ rap (enrich_genres.py, bước 5).
# Nhãn lời do máy gắn và có sai, nên chỉ dùng để loại; bài không có nhãn vẫn được giữ (false).
HAPPY_LYRICS = {"joy", "love", "surprise"}
df["sadUnfit"] = df["lyric_emotion"].isin(HAPPY_LYRICS) | df["is_rap"].eq(True).fillna(False).astype(bool)

# Chỉ giữ các fields cần thiết
KEEP = [
    "trackId", "trackName", "artists",
    "popularity", "isExplicit", "durationMs",
    "danceability", "energy", "key", "mode", "loudness",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "trackGenre", "source", "sadUnfit",
]
KEEP = [c for c in KEEP if c in df.columns]
df = df[KEEP].reset_index(drop=True)

# ── Fix lỗi scale từ nguồn merge phụ (dòng không có trackId) ────────────────
# Các dòng đến từ nguồn merge phụ (không có trackId) lưu 7 cột audio feature
# trên scale 0-100 thay vì 0-1 chuẩn Spotify, đồng thời pre-normalize sẵn
# tempo/loudness về 0-1. Hai cột này được đổi ngược về BPM / dB ở dưới.
PERCENT_SCALE_COLS = [
    "danceability", "energy", "acousticness", "valence",
    "speechiness", "instrumentalness", "liveness",
]
is_percent_scale = df[PERCENT_SCALE_COLS].gt(1).any(axis=1)
print(f"Dòng dính lỗi scale (nguồn phụ, không trackId): {is_percent_scale.sum()}")

df.loc[is_percent_scale, PERCENT_SCALE_COLS] = df.loc[is_percent_scale, PERCENT_SCALE_COLS] / 100

is_noelmurti = df["source"].eq("noelmurti").fillna(False) if df["source"].notna().any() else is_percent_scale

# loudness -> dB cho nguồn noelmurti.
# Nguồn lưu loudness đã chuẩn hoá theo (dB + 50.06) / 55.04 với dB làm tròn 0.01:
# loudness * 5504 luôn là số nguyên (12,061 / 12,061 dòng). Công thức suy ngược khi ghép
# 718 bài của nguồn này với maharshipandya/spotify-tracks-dataset: lệch trung vị 0.003 dB,
# 95.1% lệch <= 0.05 dB, 99.7% lệch <= 0.5 dB (phần còn lại là bản thu khác của cùng bài).
NOELMURTI_LOUD_MIN_CDB, NOELMURTI_LOUD_RANGE_CDB = -5006, 5504   # đơn vị 0.01 dB
df.loc[is_noelmurti, "loudness"] = (
    (df.loc[is_noelmurti, "loudness"] * NOELMURTI_LOUD_RANGE_CDB).round() + NOELMURTI_LOUD_MIN_CDB
) / 100
# Dòng sai scale mà không thuộc noelmurti (không kỳ vọng có): không suy được dB -> null.
df.loc[is_percent_scale & ~is_noelmurti, "loudness"] = float("nan")

# tempo -> tempoBpm (BPM thật) cho MỌI dòng, rồi chuẩn hoá cùng một công thức.
# - Nguồn victorhu / abhiramag: tempo đã là BPM.
# - Nguồn noelmurti: tempo đã chuẩn hoá sẵn theo (BPM - 31) / 169 với BPM nguyên.
#   Công thức này suy ngược khi ghép 716 bài của nguồn này với maharshipandya/spotify-tracks-dataset
#   (tempo * 169 luôn là số nguyên; độ lệch BPM - 169*tempo có trung vị 31.0, IQR 30.9–31.1).
#   Giữ nguyên giá trị pre-normalized như trước sẽ làm 2 nhóm lệch thang: 100 BPM -> 0.286 vs 0.408.
NOELMURTI_TEMPO_MIN, NOELMURTI_TEMPO_RANGE = 31, 169
df["tempoBpm"] = df["tempo"]
df.loc[is_noelmurti, "tempoBpm"] = (
    df.loc[is_noelmurti, "tempo"].clip(0, 1) * NOELMURTI_TEMPO_RANGE + NOELMURTI_TEMPO_MIN
).round()
df["tempoBpm"] = df["tempoBpm"].round(3)

# Chuẩn hoá về [0,1], khớp normalizeTempo() bên Backend (TEMPO_MIN_BPM=60, TEMPO_RANGE_BPM=140, tức 60–200 BPM).
TEMPO_MIN_BPM = 60
TEMPO_RANGE_BPM = 140
df["tempo"] = ((df["tempoBpm"] - TEMPO_MIN_BPM) / TEMPO_RANGE_BPM).clip(0, 1)

assert not any(c.startswith("mood_") for c in df.columns)
assert df["isExplicit"].dtype.name == "boolean"
assert df["sadUnfit"].dtype == bool
assert not df.duplicated(subset=["trackName", "artists"]).any()
assert dedup_keys.is_unique
assert df["trackId"].dropna().is_unique
assert (df.loc[is_percent_scale, PERCENT_SCALE_COLS] <= 1.0001).all().all()
assert df.loc[is_percent_scale & ~is_noelmurti, "loudness"].isna().all()
assert df.loc[is_noelmurti, "loudness"].dropna().between(-50.06, 4.98).all()
assert df["tempo"].notna().all()
assert df["tempo"].between(0, 1).all()
assert df["mode"].dropna().isin([0, 1]).all()
assert df["key"].dropna().between(0, 11).all()
print(f"Có mode: {df['mode'].notna().sum()} / {len(df)}")
print(f"Không hợp nhật ký buồn (sadUnfit): {df['sadUnfit'].sum()} / {len(df)}")

# tempoBpm đứng ngay sau tempo
cols = list(df.columns)
cols.remove("tempoBpm")
cols.insert(cols.index("tempo") + 1, "tempoBpm")
df = df[cols]

# Lưu 3 formats
df.to_csv("music.csv", index=False, encoding="utf-8-sig")
df.to_parquet("music.parquet", index=False)
df.to_json("music.json", orient="records", force_ascii=False, indent=2)

print(f"\nDone! {len(df)} unique tracks")
print(f"Columns ({len(df.columns)}): {list(df.columns)}")
