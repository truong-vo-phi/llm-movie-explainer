"""Stage 2.1: Data Enrichment from TMDB API"""
import pandas as pd
from logger import setup_logger
import requests
import time
from tqdm import tqdm  # Thư viện tạo thanh tiến trình

# Config
TMDB_API_KEY = "c9d6a31b6a57fa06d50d2d560270cfea"
LINKS_FILE = "ml-latest-small/links.csv"
OUTPUT_META_DATA = "movie_metadata_rich.csv"

logger = setup_logger()


def get_movie_metadata(tmdb_id) -> dict:
    """Hàm gọi API lấy thông tin phim"""
    if pd.isna(tmdb_id):
        logger.warning(f"TMDB ID is missing for movie ID: {tmdb_id}")
        return None

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={TMDB_API_KEY}&append_to_response=credits"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()

            # Lấy đạo diễn
            director = next((x['name'] for x in data['credits']
                            ['crew'] if x['job'] == 'Director'), "Unknown")
            # Lấy 3 diễn viên chính
            cast = [x['name'] for x in data['credits']['cast'][:3]]
            # Lấy thể loại
            genres = [x['name'] for x in data['genres']]

            return {
                "tmdbId": tmdb_id,
                "title": data.get("title"),
                "overview": data.get("overview"),
                "release_date": data.get("release_date"),
                "genres": ", ".join(genres),
                "director": director,
                "cast": ", ".join(cast)
            }
    except Exception as e:
        logger.warning(f"Error fetching ID {tmdb_id}: {e}")
    return None


# --- EXECUTION ---
if __name__ == "__main__":
    # 1. Đọc file links
    links_df = pd.read_csv(LINKS_FILE)
    # LƯU Ý: Để test code, bạn nên chạy thử với 50 phim trước
    # links_df = links_df.head
    metadata_list = []

    logger.info("Đang crawl dữ liệu từ TMDB...")
    for tmdb_id in tqdm(links_df['tmdbId']):
        info = get_movie_metadata(tmdb_id)
        if info:
            metadata_list.append(info)
        time.sleep(0.1)  # Ngừng 0.1 giây giữa mỗi request

    # 2. Save result
    metadata_df = pd.DataFrame(metadata_list)
    metadata_df.to_csv(OUTPUT_META_DATA, index=False)
    logger.info(
        f"Saved {len(metadata_list)} movie metadata to {OUTPUT_META_DATA}")
