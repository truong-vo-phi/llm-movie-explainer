"""Stage 2.2: Prompt Creation for Local LLM"""
# Giả sử bạn đã có metadata_df từ bước 1 và ratings_df đã sort theo thời gian
# ratings_df = pd.read_csv("ratings.csv")
from logger import setup_logger
logger = setup_logger()


def create_prompt(user_history_items, target_item_info):
    """
    user_history_items: List các dictionary thông tin phim user đã xem
    target_item_info: Dictionary thông tin phim mục tiêu
    """

    # 1. Xây dựng phần Context (Lịch sử)
    history_text = ""
    for idx, item in enumerate(user_history_items[-5:]):  # Lấy 5 phim gần nhất
        history_text += f"- Phim {idx+1}: {item['title']} ({item['genres']}). Nội dung: {item['overview'][:100]}...\n"

    # 2. Xây dựng phần Target
    target_text = (
        f"Tên phim: {target_item_info['title']}\n"
        f"Thể loại: {target_item_info['genres']}\n"
        f"Đạo diễn: {target_item_info['director']}\n"
        f"Diễn viên: {target_item_info['cast']}\n"
        f"Nội dung: {target_item_info['overview']}"
    )

    # 3. Ghép thành Prompt hoàn chỉnh
    full_prompt = f"""
        [System]
        Bạn là chuyên gia điện ảnh. Hãy giải thích tại sao người dùng thích phim mục tiêu dựa trên lịch sử xem của họ.

        [User History]
        Người dùng này đã xem và thích các phim sau:
        {history_text}

        [Target Movie]
        Người dùng vừa xem phim này:
        {target_text}

        [Task]
        Hãy viết một lời giải thích ngắn gọn (2-3 câu, tiếng Việt) về lý do tại sao phim [Target Movie] phù hợp với sở thích của người dùng này. Tập trung vào sự tương đồng về thể loại, nội dung hoặc phong cách đạo diễn.
        """
    logger.info("Created prompt for target movie: {}".format(
        target_item_info['title']))
    return full_prompt.strip()
