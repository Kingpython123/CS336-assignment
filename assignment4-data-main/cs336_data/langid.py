"""语言识别。

用 fastText 官方预训练的语言识别模型(lid.176.bin)判断一段文本
主要是用哪种语言写的,并给出置信度分数。
"""

import fasttext

from cs336_data.common import get_shared_assets_path

# fastText 标签统一带有 "__label__" 前缀,例如 "__label__en"。
# 识别结果需要去掉这个前缀,只保留语言代码本身。
_FASTTEXT_LABEL_PREFIX = "__label__"

# 模块级缓存:模型只在第一次调用时从磁盘加载一次,
# 后续调用直接复用已经加载好的对象,避免重复付出 I/O 和反序列化开销。
_model: fasttext.FastText._FastText | None = None


def _get_model() -> fasttext.FastText._FastText:
    """惰性加载并缓存语言识别模型。"""
    global _model
    if _model is None:
        model_path = get_shared_assets_path() / "classifiers" / "lid.176.bin"
        _model = fasttext.load_model(str(model_path))
    return _model


def identify_language(text: str) -> tuple[str, float]:
    """识别一段文本的主要语言。

    Args:
        text: 待识别的文本。

    Returns:
        (语言代码, 置信度分数) 的元组,例如 ("en", 0.98)。
    """
    model = _get_model()

    # fastText 按行处理文本,输入不能包含换行符,否则会报错。
    # 用空格替换换行,把多行文本压成单行,不影响语言识别的效果。
    cleaned_text = text.replace("\n", " ")

    labels, scores = model.predict(cleaned_text, k=1)
    language = labels[0].removeprefix(_FASTTEXT_LABEL_PREFIX)
    score = float(scores[0])
    return language, score
