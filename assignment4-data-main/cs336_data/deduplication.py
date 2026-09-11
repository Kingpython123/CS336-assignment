"""精确行去重(Exact Line Deduplication)。

网页之间存在大量逐行重复的模板内容(导航栏、页脚等)。这个模块通过
两遍扫描的方式,删除在整个语料库(所有输入文件合起来看)中出现超过
一次的行,只保留每个文件里独一无二的那些行。
"""

import hashlib
import os
from collections import Counter
from pathlib import Path


def _hash_line(line: str) -> str:
    """计算一行文本的哈希值,用作频率统计字典的 key。

    使用哈希而不是原始文本作为 key,是为了控制内存占用:无论原始行
    有多长,哈希值的大小都是固定的,这在语料库很大时能显著节省内存。
    """
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
) -> None:
    """对多个输入文件执行精确行去重,把结果写到输出目录。

    在整个输入文件集合(而不是单个文件内部)中,统计每一行出现的
    次数,只保留恰好出现一次的行,写到与输入文件同名的输出文件中。

    Args:
        input_files: 输入文件路径列表。
        output_directory: 输出目录,每个输入文件会在这里生成一个
            同名的输出文件。
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    # 第一遍扫描:统计每一行(用哈希表示)在全部输入文件中出现的总次数。
    line_counts: Counter[str] = Counter()
    for input_file in input_files:
        with open(input_file, encoding="utf-8") as f:
            for line in f:
                line_counts[_hash_line(line)] += 1

    # 第二遍扫描:只保留那些全局出现次数恰好为 1 的行,写到输出目录。
    for input_file in input_files:
        input_path = Path(input_file)
        output_path = output_directory / input_path.name
        with (
            open(input_path, encoding="utf-8") as infile,
            open(output_path, "w", encoding="utf-8") as outfile,
        ):
            for line in infile:
                if line_counts[_hash_line(line)] == 1:
                    outfile.write(line)
