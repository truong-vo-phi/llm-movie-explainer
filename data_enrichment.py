"""
Stage 2.1: Script làm giàu dữ liệu (Data Enrichment) từ The Movie Database (TMDB) API.
Script này sử dụng danh sách TMDB ID để truy vấn thông tin chi tiết về phim 
bao gồm: Đạo diễn, Diễn viên, Thể loại, Tóm tắt nội dung và các thông tin metadata khác.
"""

import time
import os
import logging
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

# Thiết lập Logger
# Nếu module logger.py không tồn tại, sử dụng cấu hình logging cơ bản
try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EnrichmentConfig:
    """
    Lớp dữ liệu (Dataclass) dùng để lưu trữ cấu hình cho quy trình làm giàu dữ liệu.
    Sử dụng frozen=True để đảm bảo cấu hình không bị thay đổi trong quá trình chạy (immutable).
    """
    # Khóa API để truy cập The Movie Database (Nên được bảo mật trong môi trường thực tế)
    tmdb_api_key: str = "c9d6a31b6a57fa06d50d2d560270cfea"
    
    # Đường dẫn đến tập tin đầu vào chứa các liên kết ID phim (yêu cầu cột 'tmdbId')
    input_file_path: Path = Path("ml-latest-small/links.csv")
    
    # Đường dẫn đến tập tin đầu ra sẽ chứa metadata đã được làm giàu
    output_file_path: Path = Path("movie_metadata_rich.csv")
    
    # Giới hạn số lượng phim để kiểm thử (đặt None để chạy toàn bộ dữ liệu)
    testing_limit: Optional[int] = 1000
    
    # Thời gian chờ (tính bằng giây) giữa các yêu cầu API để tránh bị giới hạn (rate limiting)
    request_delay_seconds: float = 0.1
    
    # Thời gian chờ tối đa cho một yêu cầu mạng (timeout)
    request_timeout_seconds: int = 10


@dataclass
class MovieMetadata:
    """
    Lớp dữ liệu đại diện cho thông tin chi tiết của một bộ phim.
    Được sử dụng để định nghĩa rõ ràng các trường dữ liệu thu thập được.
    """
    tmdb_id: int
    title: str
    overview: str
    release_date: str
    genres: str
    director: str
    cast: str  # Danh sách các diễn viên chính

    def to_dictionary(self) -> Dict[str, Any]:
        """
        Chuyển đổi đối tượng dữ liệu thành từ điển (dictionary).
        Hữu ích cho việc lưu trữ vào DataFrame hoặc JSON.
        """
        return asdict(self)


class TMDBService:
    """
    Lớp dịch vụ chịu trách nhiệm giao tiếp với The Movie Database (TMDB) API.
    Quản lý phiên làm việc (Session), xử lý lỗi và trích xuất dữ liệu.
    """
    
    BASE_API_URL = "https://api.themoviedb.org/3/movie"

    def __init__(self, api_key: str):
        """
        Khởi tạo dịch vụ với API Key.
        Thiết lập session với cơ chế thử lại (retry) tự động để tăng độ ổn định.
        """
        self.api_key = api_key
        self.session = self._create_retry_session()

    def _create_retry_session(self, retries: int = 3, backoff_factor: float = 0.3) -> requests.Session:
        """
        Tạo một requests Session với cấu hình tự động thử lại khi gặp lỗi kết nối hoặc lỗi server (5xx).
        """
        session = requests.Session()
        retry = Retry(
            total=retries,
            read=retries,
            connect=retries,
            backoff_factor=backoff_factor,
            status_forcelist=(500, 502, 504),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        return session

    def fetch_movie_details(self, tmdb_id: float, timeout: int = 10) -> Optional[MovieMetadata]:
        """
        Gửi yêu cầu đến API để lấy thông tin chi tiết phim theo ID.
        
        Tham số:
            tmdb_id: ID của phim trên hệ thống TMDB (có thể là float từ pandas, sẽ được chuyển thành int).
            timeout: Thời gian chờ tối đa cho request.
            
        Trả về:
            Đối tượng MovieMetadata nếu thành công, hoặc None nếu thất bại.
        """
        if pd.isna(tmdb_id):
            logger.warning("Bỏ qua: TMDB ID không hợp lệ (NaN).")
            return None

        clean_tmdb_id = int(tmdb_id)
        endpoint_url = f"{self.BASE_API_URL}/{clean_tmdb_id}"
        
        query_parameters = {
            'api_key': self.api_key,
            'append_to_response': 'credits'  # Yêu cầu thêm thông tin đoàn làm phim và diễn viên
        }

        try:
            response = self.session.get(endpoint_url, params=query_parameters, timeout=timeout)
            
            if response.status_code == 200:
                return self._parse_movie_response(clean_tmdb_id, response.json())
            elif response.status_code == 404:
                logger.warning(f"Không tìm thấy dữ liệu cho phim có ID {clean_tmdb_id} trên TMDB.")
            else:
                logger.error(f"Lỗi API khi truy vấn ID {clean_tmdb_id}: Mã lỗi {response.status_code}")
                
        except requests.RequestException as e:
            logger.exception(f"Gặp lỗi khi kết nối hoặc truy vấn ID {clean_tmdb_id}: {e}")
            
        return None

    def _parse_movie_response(self, tmdb_id: int, data: Dict[str, Any]) -> MovieMetadata:
        """
        Hàm nội bộ để phân tích (parse) dữ liệu JSON trả về từ API và chuyển thành đối tượng MovieMetadata.
        """
        credits_data = data.get('credits', {})
        crew_list = credits_data.get('crew', [])
        cast_list = credits_data.get('cast', [])

        # Trích xuất tên Đạo diễn (Director)
        # Sử dụng next() với generator để tìm người đầu tiên có job là Director
        director_name = next(
            (member['name'] for member in crew_list if member.get('job') == 'Director'), 
            "Unknown"
        )
        
        # Trích xuất tên 3 diễn viên hàng đầu
        top_cast_names = [actor['name'] for actor in cast_list[:3]]
        
        # Trích xuất danh sách thể loại phim
        genre_names = [genre['name'] for genre in data.get('genres', [])]
        
        return MovieMetadata(
            tmdb_id=tmdb_id,
            title=data.get("title", "Unknown"),
            overview=data.get("overview", ""),
            release_date=data.get("release_date", ""),
            genres=", ".join(genre_names),
            director=director_name,
            cast=", ".join(top_cast_names)
        )


def run_data_enrichment_process() -> None:
    """
    Hàm chính điều phối toàn bộ quy trình làm giàu dữ liệu.
    1. Đọc danh sách ID phim.
    2. Gọi API để lấy dữ liệu.
    3. Lưu kết quả xuống file.
    """
    config = EnrichmentConfig()
    
    # Kiểm tra sự tồn tại của file input
    if not os.path.exists(config.input_file_path):
        logger.error(f"Không tìm thấy tập tin đầu vào: {config.input_file_path}")
        return

    logger.info(f"Đang đọc dữ liệu liên kết từ: {config.input_file_path}")
    links_dataframe = pd.read_csv(config.input_file_path)

    # Áp dụng giới hạn số lượng phim nếu đang trong chế độ kiểm thử
    if config.testing_limit:
        logger.info(f"Đang chạy ở chế độ kiểm thử: Giới hạn xử lý {config.testing_limit} phim.")
        links_dataframe = links_dataframe.head(config.testing_limit)

    tmdb_service = TMDBService(api_key=config.tmdb_api_key)
    metadata_collection: List[Dict[str, Any]] = []

    logger.info("Bắt đầu quy trình thu thập dữ liệu từ TMDB...")
    
    # Sử dụng thư viện tqdm để hiển thị thanh tiến trình
    # Chuyển đổi Series sang list để tqdm hiển thị chính xác hơn
    tmdb_ids_to_process = links_dataframe['tmdbId'].tolist()
    
    pbar = tqdm(tmdb_ids_to_process, desc="Đang tải thông tin phim")
    for tmdb_id in pbar:
        movie_metadata = tmdb_service.fetch_movie_details(
            tmdb_id, 
            timeout=config.request_timeout_seconds
        )
        
        if movie_metadata:
            metadata_collection.append(movie_metadata.to_dictionary())
        
        # Nghỉ giữa các request để tôn trọng giới hạn tốc độ (Rate Limit)
        time.sleep(config.request_delay_seconds)

    # Lưu kết quả cuối cùng
    if metadata_collection:
        result_dataframe = pd.DataFrame(metadata_collection)
        
        # Đảm bảo thư mục cha tồn tại trước khi lưu
        if config.output_file_path.parent:
            os.makedirs(config.output_file_path.parent, exist_ok=True)
            
        result_dataframe.to_csv(config.output_file_path, index=False)
        logger.info(f"✅ Hoàn tất! Đã lưu dữ liệu của {len(metadata_collection)} phim vào '{config.output_file_path}'.")
    else:
        logger.warning("⚠️ Không thu thập được dữ liệu nào trong quá trình chạy.")


if __name__ == "__main__":
    run_data_enrichment_process()