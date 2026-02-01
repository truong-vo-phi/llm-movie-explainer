"""
Stage 2.2: Prompt Creation for Local LLM
Mô-đun này chịu trách nhiệm tạo câu nhắc (script) để gửi đến mô hình ngôn ngữ cục bộ (Local LLM).
"""

from dataclasses import dataclass, field
from typing import List, Dict, Union, Any
import logging

try:
    from logger import setup_logger
    logger = setup_logger()
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


@dataclass
class MovieContext:
    """
    Lớp dữ liệu (Dataclass) đại diện cho thông tin ngữ cảnh của một bộ phim.
    Được sử dụng để chuẩn hóa dữ liệu đầu vào cho việc tạo prompt.
    """
    title: str
    genres: str
    overview: str
    director: str = "Unknown"
    cast: str = "Unknown"

    @classmethod
    def from_dictionary(cls, data: Dict[str, Any]) -> 'MovieContext':
        """
        Phương thức tiện ích để tạo đối tượng MovieContext từ từ điển.
        Giúp xử lý an toàn các trường dữ liệu có thể bị thiếu.
        """
        return cls(
            title=data.get("title", "Unknown"),
            genres=data.get("genres", "Unknown"),
            overview=data.get("overview", ""),
            director=data.get("director", "Unknown"),
            cast=data.get("cast", "Unknown")
        )


def create_explanation_prompt(user_history_movies: List[Union[Dict[str, Any], MovieContext]], 
                            target_movie_info: Union[Dict[str, Any], MovieContext]) -> str:
    """
    Tạo prompt đầy đủ để yêu cầu LLM giải thích sự phù hợp của phim mục tiêu.

    Tham số:
        user_history_movies: Danh sách thông tin các phim người dùng đã xem (Dict hoặc MovieContext).
        target_movie_info: Thông tin về bộ phim mục tiêu cần giải thích (Dict hoặc MovieContext).

    Trả về:
        Chuỗi ký tự (string) chứa prompt đã được định dạng.
    """
    
    # 0. Chuẩn hóa dữ liệu đầu vào về dạng Dataclass
    # Việc này đảm bảo code phía dưới luôn làm việc với đối tượng thống nhất
    normalized_history: List[MovieContext] = []
    for item in user_history_movies:
        if isinstance(item, dict):
            normalized_history.append(MovieContext.from_dictionary(item))
        elif isinstance(item, MovieContext):
            normalized_history.append(item)
            
    normalized_target: MovieContext
    if isinstance(target_movie_info, dict):
        normalized_target = MovieContext.from_dictionary(target_movie_info)
    else:
        normalized_target = target_movie_info

    # 1. Xây dựng phần Context (Lịch sử xem phim)
    # Lấy 5 phim gần nhất để đảm bảo độ dài prompt hợp lý
    history_context_buffer = ""
    start_index = 0
    recent_movies_limit = 5
    
    recent_history = normalized_history[-recent_movies_limit:]
    
    for index, movie in enumerate(recent_history):
        # Cắt ngắn nội dung tóm tắt để tiết kiệm token
        overview_snippet = movie.overview[:100]
        history_context_buffer += (
            f"- Phim {index + 1}: {movie.title} ({movie.genres}). "
            f"Nội dung: {overview_snippet}...\n"
        )

    # 2. Xây dựng phần Target (Phim mục tiêu)
    target_movie_context = (
        f"Tên phim: {normalized_target.title}\n"
        f"Thể loại: {normalized_target.genres}\n"
        f"Đạo diễn: {normalized_target.director}\n"
        f"Diễn viên: {normalized_target.cast}\n"
        f"Nội dung: {normalized_target.overview}"
    )

    # 3. Ghép thành Prompt hoàn chỉnh
    system_instruction = "[System]\nBạn là chuyên gia điện ảnh. Hãy giải thích tại sao người dùng thích phim mục tiêu dựa trên lịch sử xem của họ."
    
    user_history_section = f"[User History]\nNgười dùng này đã xem và thích các phim sau:\n{history_context_buffer}"
    
    target_movie_section = f"[Target Movie]\nNgười dùng vừa xem phim này:\n{target_movie_context}"
    
    task_instruction = (
        "[Task]\n"
        "Hãy viết một lời giải thích ngắn gọn (2-3 câu, tiếng Việt) về lý do tại sao phim [Target Movie] "
        "phù hợp với sở thích của người dùng này. Tập trung vào sự tương đồng về thể loại, nội dung hoặc phong cách đạo diễn."
    )
    
    final_prompt = f"""
        {system_instruction}

        {user_history_section}

        {target_movie_section}

        {task_instruction}
        """

    logger.info(f"Đã tạo prompt cho phim mục tiêu: {normalized_target.title}")
    
    return final_prompt.strip()

# Bí danh (Alias) để giữ tương thích ngược nếu cần, hoặc có thể thay thế hoàn toàn calls cũ
create_prompt = create_explanation_prompt
