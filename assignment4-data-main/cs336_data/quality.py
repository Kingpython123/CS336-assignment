"""基于规则的文本质量过滤(Gopher quality filters)。

参考 DeepMind Gopher 论文中使用的一套启发式规则,用简单的统计特征
(文档长度、平均词长、行结尾符号、词的字母含量)快速筛掉明显低质量
的文本,不需要训练任何模型。
"""

# 省略号有两种常见写法:三个连续的英文点,或 Unicode 的单字符省略号。
_ELLIPSIS_SUFFIXES = ("...", "\u2026")

_MIN_WORDS = 50
_MAX_WORDS = 100_000
_MIN_MEAN_WORD_LENGTH = 3
_MAX_MEAN_WORD_LENGTH = 10
_MAX_ELLIPSIS_LINE_RATIO = 0.30
_MIN_ALPHABETIC_WORD_RATIO = 0.80


def gopher_quality_filter(text: str) -> bool:
    """判断文本是否满足 Gopher 质量规则。

    四条规则任意一条不满足,就返回 False。全部满足才返回 True。

    Args:
        text: 待检测的文本。

    Returns:
        True 表示通过质量检测,False 表示应被过滤掉。
    """
    # 用空白字符切分作为“词”的定义,不使用 nltk.word_tokenize,
    # 避免引入额外的分词数据下载依赖,保持离线可用。
    words = text.split()
    num_words = len(words)

    # 规则一:文档长度必须落在 [50, 100000] 个词之间。
    if num_words < _MIN_WORDS or num_words > _MAX_WORDS:
        return False

    # 规则二:平均词长必须落在 [3, 10] 个字符之间。
    # 注意这里的“词”沿用上面 split() 的结果,标点会附着在词尾一起计入长度,
    # 这跟测试用例里手动计算的方式是一致的。
    mean_word_length = sum(len(word) for word in words) / num_words
    if mean_word_length < _MIN_MEAN_WORD_LENGTH or mean_word_length > _MAX_MEAN_WORD_LENGTH:
        return False

    # 规则三:以省略号结尾的行,占比不能超过 30%。
    lines = text.split("\n")
    ellipsis_line_count = sum(
        1 for line in lines if line.rstrip().endswith(_ELLIPSIS_SUFFIXES)
    )
    if ellipsis_line_count / len(lines) > _MAX_ELLIPSIS_LINE_RATIO:
        return False

    # 规则四:含有至少一个字母字符的词,占比不能低于 80%。
    # 用 any(c.isalpha() ...) 而不是 word.isalpha(),因为像 "abc123" 这种
    # 词只要包含字母就该算数,不要求整个词全部由字母组成。
    alphabetic_word_count = sum(
        1 for word in words if any(char.isalpha() for char in word)
    )
    if alphabetic_word_count / num_words < _MIN_ALPHABETIC_WORD_RATIO:
        return False

    return True
