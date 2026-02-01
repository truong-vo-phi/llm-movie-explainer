"""
Logger tiện dụng cho Jupyter Notebook.
Hỗ trợ màu sắc theo level (INFO, WARNING, ERROR) và hiển thị thời gian.
"""
import logging
import sys


class ColorFormatter(logging.Formatter):
    """
    Formatter hỗ trợ tô màu log theo level để hiển thị đẹp trên Jupyter Notebook.

    - INFO    : xanh lá
    - WARNING : vàng
    - ERROR   : đỏ
    """

    COLORS = {
        logging.INFO: "\033[32m",     # xanh lá
        logging.WARNING: "\033[33m",  # vàng
        logging.ERROR: "\033[31m",    # đỏ
    }
    RESET = "\033[0m"

    def format(self, record):
        """
        Ghi đè phương thức format để chèn mã màu ANSI theo level của log.

        :param record: logging.LogRecord
        :return: Chuỗi log đã được format và tô màu
        """
        color = self.COLORS.get(record.levelno, "")
        message = super().format(record)
        return f"{color}{message}{self.RESET}"


def setup_logger(name="NotebookLogger"):
    """
    Khởi tạo và cấu hình logger cho Jupyter Notebook.

    Logger hỗ trợ:
    - Mức log: INFO, WARNING, ERROR
    - Hiển thị màu theo level
    - Hiển thị thời gian (HH:MM:SS)

    :param name: Tên logger
    :return: logging.Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = ColorFormatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
