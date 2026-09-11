"""PII(个人身份信息)掩码。

网页文本里常常混有邮箱、电话号码、IP 地址等能用来定位或识别具体个人的
信息。为了不让训练出来的语言模型记住并在推理时吐出这些真实信息,我们
在训练数据构建阶段就把它们替换成统一的占位符。

三个函数都遵循同样的接口约定:输入一段文本,返回 (替换后的文本, 替换次数)。
"""

import re

# 预编译正则表达式,避免每次调用函数时重新编译带来的开销。
# 处理海量文档时,这个函数会被调用成千上万次,预编译是常见的性能优化。

# 邮箱地址:形如 local-part@domain.tld
# local-part 允许字母、数字，以及常见的 . _ % + - 符号
# domain 允许字母、数字、点、连字符，最后跟一个至少两位字母的顶级域名
_EMAIL_PATTERN = re.compile(
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
)

# 美国电话号码:允许可选的国家码(+1)、可选的括号包裹区域码、
# 以及用连字符、空格或点分隔的三段数字(3-3-4)。
# 也兼容完全没有分隔符的十位连续数字,例如 2831823829。
_PHONE_PATTERN = re.compile(
    r"(?:\+?1[-.\s]?)?"          # 可选的国家码 +1
    r"\(?\d{3}\)?"               # 区域码,括号可选
    r"[-.\s]?"                   # 区域码与中间三位之间的分隔符,可选
    r"\d{3}"                     # 中间三位
    r"[-.\s]?"                   # 中间三位与末尾四位之间的分隔符,可选
    r"\d{4}"                     # 末尾四位
)

# IPv4 地址:四段 0-255 的数字,用点分隔。
# 每一段用 25[0-5]|2[0-4]\d|[01]?\d\d? 来限制范围在 0-255 之内,
# 而不是简单地用 \d{1,3},避免把 999.999.999.999 这种非法地址也当成 IP。
_IP_PATTERN = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)


def mask_emails(text: str) -> tuple[str, int]:
    """将文本中的邮箱地址替换为 |||EMAIL_ADDRESS|||。"""
    masked_text, count = _EMAIL_PATTERN.subn("|||EMAIL_ADDRESS|||", text)
    return masked_text, count


def mask_phone_numbers(text: str) -> tuple[str, int]:
    """将文本中的美国电话号码替换为 |||PHONE_NUMBER|||。"""
    masked_text, count = _PHONE_PATTERN.subn("|||PHONE_NUMBER|||", text)
    return masked_text, count


def mask_ips(text: str) -> tuple[str, int]:
    """将文本中的 IPv4 地址替换为 |||IP_ADDRESS|||。"""
    masked_text, count = _IP_PATTERN.subn("|||IP_ADDRESS|||", text)
    return masked_text, count
