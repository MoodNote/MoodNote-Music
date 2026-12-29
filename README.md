# MoodNote Music Dataset

Bộ dataset nhạc dành cho ứng dụng MoodNote, tổng hợp từ nhiều nguồn Spotify, tập trung vào các nghệ sĩ phổ biến tại Việt Nam (nhạc Việt, K-pop, J-pop, Âu Mỹ...).

## Pipeline

```
download_music.py  →  enrich_genres.py  →  clean_music.py
                                                 ↓
                                music.csv / music.json / music.parquet
```

`download_music.py` stream từng dataset nguồn và lọc theo allowlist nghệ sĩ (`vn_artists.json`/`intl_artists.json`) NGAY khi đọc từng dòng — tránh phải tải nguyên 3 dataset (~2.6M dòng) về máy rồi mới lọc. Mỗi bước ghi ra 1 file checkpoint riêng, không ghi đè lẫn nhau, nên có thể re-run/debug từng bước độc lập.

| Bước | File                | Input                                              | Output                                              |
| ---- | ------------------- | -------------------------------------------------- | --------------------------------------------------- |
| 1    | `download_music.py` | HuggingFace (3 datasets, streaming) + artist lists | `music_filtered.csv` (snake_case, đã lọc allowlist) |
| 2    | `enrich_genres.py`  | `music_filtered.csv` + HuggingFace (genre dataset) | `music_enriched.csv` (+ cột `track_genre`, `lyric_emotion`, `is_rap`)          |
| 3    | `clean_music.py`    | `music_enriched.csv`                               | `music.csv` / `music.json` / `music.parquet`        |

Genre match rate hiện ~9% — giới hạn cấu trúc do dataset genre (114k dòng, sample cân bằng 125 genre, thiên nhạc phương Tây) ít overlap với allowlist nghệ sĩ VN/K-pop/quốc tế, không phải bug.

Các file checkpoint (`music_filtered.csv`, `music_enriched.csv`) và output cuối (`music.csv`/`music.json`/`music.parquet`) đều được gitignore — sinh lại được từ pipeline, không commit vào git.

### Chạy

```bash
pip install -r requirements.txt
python download_music.py
python enrich_genres.py
python clean_music.py
```

## Nguồn dữ liệu

| Dataset                                                                                                        | Đặc điểm                                                                                                                                     |
| -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| [VictorHu0602/spotifymusic_73countries](https://huggingface.co/datasets/VictorHu0602/spotifymusic_73countries) | 1.7M rows, 73 quốc gia, có Spotify ID + audio features                                                                                       |
| [noelmurti/spotify_data](https://huggingface.co/datasets/noelmurti/spotify_data)                               | Có lyrics                                                                                                                                    |
| [abhiramag/spotify-data-960k](https://huggingface.co/datasets/abhiramag/spotify-data-960k)                     | 960k tracks, có lyrics                                                                                                                       |
| [maharshipandya/spotify-tracks-dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) | Dùng ở bước enrich, cung cấp `track_genre`; ở bước download là nguồn 4, chỉ lấy bài của nghệ sĩ nhạc không lời (`instrumental_artists.json`) |

Merge theo thứ tự ưu tiên: VictorHu0602 (có `trackId`) → maharshipandya (có `trackId`, chỉ nhạc không lời) → noelmurti → abhiramag.

`clean_music.py` loại các trang dịch lời (tên chứa "Translation", "Translations", "Romanized", "Romanization"), vì đó không phải bài hát.

`clean_music.py` khử trùng theo tên bài + nghệ sĩ trên dạng chuẩn hoá: tên bài bỏ khác biệt chữ hoa / thường, khoảng trắng và dấu nháy, gạch ngang cong / thẳng (NFKC, `casefold`); nghệ sĩ tách theo `,` hoặc `;` rồi chuẩn hoá và sắp xếp, nên "The Weeknd, Daft Punk" và "The Weeknd;Daft Punk" là cùng một bài. Bản được giữ: bản có `trackId`, rồi theo thứ tự nguồn (victorhu, maharshipandya, noelmurti, abhiramag), rồi `popularity` cao hơn. Sau đó mỗi `trackId` giữ một dòng.

## Danh sách nghệ sĩ

| File                        | Nội dung                                                                    |
| --------------------------- | --------------------------------------------------------------------------- |
| `vn_artists.json`           | Nghệ sĩ Việt Nam                                                            |
| `intl_artists.json`         | Nghệ sĩ quốc tế phổ biến tại VN (K-pop, J-pop, Âu Mỹ...)                    |
| `instrumental_artists.json` | Nghệ sĩ nhạc không lời (piano, lo-fi, ambient, nhạc phim), lọc ở cả 4 nguồn |

Thêm/bớt nghệ sĩ trực tiếp trong 3 file JSON, không cần sửa code.

## Schema output

| Cột                | Kiểu   | Mô tả                                                                                                                                                                    |
| ------------------ | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `trackId`          | string | Spotify ID (nullable)                                                                                                                                                    |
| `trackName`        | string | Tên bài hát                                                                                                                                                              |
| `artists`          | string | Nghệ sĩ (phân cách bởi `, `)                                                                                                                                             |
| `popularity`       | int    | Độ phổ biến Spotify (0–100, nullable)                                                                                                                                    |
| `isExplicit`       | bool   | Nội dung 18+. Nguồn noelmurti ghi `Yes`/`No`, nguồn abhiramag không có (null)                                                                                            |
| `durationMs`       | int    | Thời lượng (ms)                                                                                                                                                          |
| `danceability`     | float  |                                                                                                                                                                          |
| `energy`           | float  |                                                                                                                                                                          |
| `key`              | int    | Tông nhạc, 0–11 (C = 0, C♯/D♭ = 1, …), nullable. Nguồn noelmurti (`'D min'`) và abhiramag (`'A♯/B♭'`) được đổi về số                                                     |
| `mode`             | int    | 1 = major (trưởng), 0 = minor (thứ), nullable. victorhu: cột `mode`; noelmurti: tách từ `Key` (`'D min'` → 0, `'A Maj'` → 1); abhiramag: `'major scale'`/`'minor scale'` |
| `loudness`         | float  | dB. noelmurti: `(round(loudness_gốc*5504) - 5006) / 100` (xem lưu ý dưới)                                                                                                |
| `speechiness`      | float  |                                                                                                                                                                          |
| `acousticness`     | float  |                                                                                                                                                                          |
| `instrumentalness` | float  |                                                                                                                                                                          |
| `liveness`         | float  |                                                                                                                                                                          |
| `valence`          | float  | Cảm xúc tích cực (0–1)                                                                                                                                                   |
| `tempo`            | float  | `(tempoBpm-60)/140` clip [0,1] cho mọi dòng (khớp `normalizeTempo()` bên Backend), không null                                                                            |
| `tempoBpm`         | float  | BPM. victorhu/abhiramag: BPM gốc; noelmurti: `round(tempo_gốc*169 + 31)` (xem lưu ý dưới)                                                                                |
| `trackGenre`       | string | Thể loại, phân cách bởi `\|` khi có nhiều genre (nullable)                                                                                                               |
| `source`           | string | Nguồn của dòng: `victorhu` / `maharshipandya` / `noelmurti` / `abhiramag`                                                                                                |
| `sadUnfit`         | bool   | `true` = không hợp nhật ký buồn: lời gắn nhãn joy / love / surprise, hoặc có nghệ sĩ rap. Không có nhãn thì `false`                                                      |

### Lưu ý dòng không có `trackId`

Các dòng đến từ nguồn merge phụ (không phải `VictorHu0602`, không có `trackId`) vốn lưu 7 cột `danceability/energy/acousticness/valence/speechiness/instrumentalness/liveness` trên scale 0–100 thay vì 0–1 chuẩn Spotify, đồng thời `tempo`/`loudness` đã bị pre-normalize sẵn về 0–1. `clean_music.py` tự phát hiện (bất kỳ cột nào trong 7 cột trên > 1) và fix: chia 100 cho 7 cột, rồi đổi `tempo` và `loudness` ngược về BPM / dB (dưới đây).

Nguồn noelmurti lưu `Loudness (db)` đã chuẩn hoá theo `(dB + 50.06) / 55.04` với dB làm tròn 0.01: `loudness*5504` luôn là số nguyên. Khi ghép 718 bài của nguồn này với `maharshipandya/spotify-tracks-dataset`, giá trị đổi ngược lệch trung vị 0.003 dB, 95.1% lệch ≤ 0.05 dB, 99.7% lệch ≤ 0.5 dB. Sau bước này mọi dòng đều có `loudness` theo dB.

`tempo` luôn ở dạng chuẩn hóa [0,1], không null, cùng một công thức `(bpm-60)/140` clip [0,1] cho mọi nguồn. Nguồn noelmurti lưu `Tempo` đã chuẩn hoá theo `(BPM-31)/169` với BPM nguyên: khi ghép 716 bài của nguồn này với `maharshipandya/spotify-tracks-dataset`, `tempo*169` luôn là số nguyên và `BPM - 169*tempo` có trung vị 31.0 (IQR 30.9–31.1). `clean_music.py` đổi ngược về `tempoBpm` rồi mới chuẩn hoá, để 100 BPM ra cùng một giá trị (0.286) ở mọi nguồn.
