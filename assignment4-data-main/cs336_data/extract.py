"""HTML -> 纯文本抽取。

Common Crawl 的 WARC 文件里,网页内容是原始的 HTML 字节流(bytes)。
这个模块负责把这些字节流转换成可读的纯文本(str),供后续的语言识别、
质量过滤等模块使用。

核心问题:
1. 字节 -> 字符串:HTML 页面的字符编码不是固定的(大部分是 UTF-8,但也有
   GBK、Latin-1 等其他编码),需要先检测编码再解码。
2. HTML -> 纯文本:去掉标签、脚本、样式等,只保留人眼可读的正文内容。
"""

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str:
    """从原始 HTML 字节串中抽取纯文本。

    Args:
        html_bytes: 网页的原始字节内容(未解码)。

    Returns:
        抽取出的纯文本字符串。
    """
    # 1. 先尝试用最常见的 UTF-8 解码。绝大多数网页(约98%)都是 UTF-8。
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # 2. UTF-8 解码失败,说明这不是 UTF-8 编码的页面,用 resiliparse
        #    自带的编码检测器猜测真正的编码,再用检测结果重新解码。
        #    errors="replace" 做兜底:即使检测到的编码依然不能完美解码
        #    某些字节(比如检测本身不准确,或者文件被截断),也不要抛异常
        #    中断整个流水线,而是用 U+FFFD 替换掉无法解码的字节。
        detected_encoding = detect_encoding(html_bytes)
        html_str = html_bytes.decode(detected_encoding, errors="replace")

    # 3. 调用 resiliparse 的抽取器,把 HTML 结构去掉,只留正文文本。
    return extract_plain_text(html_str)
