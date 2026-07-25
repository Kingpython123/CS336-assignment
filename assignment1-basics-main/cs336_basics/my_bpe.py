"""我自己写的 BPE 训练实现。"""
"写预分词函数"
import regex as re
from collections import Counter

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

#re.escape(字符串) 会把字符串里所有正则特殊符号前面加上反斜杠 \，让它们变回"普通字符"的意思
#这个写法意思是"对 sorted_specials 里的每个元素 tok，都算一次 re.escape(tok)"
#本质上像是一个"循环"，但写在一行里，可以直接塞进 join() 里用
#"|".join(列表) —— 把多个字符串拼成一个"或"表达式
# 分隔符.join(列表)会把列表里的字符串一个个用"分隔符"粘起来。
#re.split(正则, 文本) 会在所有匹配正则的地方把文本切断，返回切出来的各段（不包含匹配到的部分本身）。
def _pretokenize(text:str, special_tokens: list[str]) -> Counter:
    counts = Counter()
    if special_tokens:  #如果非空，就按照特殊文本开始切
        sorted_specials = sorted(special_tokens, key=len, reverse=True)  #sorted函数目的是返回一个新的，排好序的列表，按长度从大到小排
        split_pat = "|".join(re.escape(tok) for tok in sorted_specials) 
        segments = re.split(split_pat, text)
    else:
        segments = [text]
#遍历每一段 segment，用正则找出每个 pre-token，转成单字节 tuple，计数。
    for segment in segments:
        for match in re.finditer(PAT, segment):#依次找出文本里面所有匹配正则项的地方，找到一个就产出一个match
            piece = match.group()#取出匹配到的字符
            token = tuple(bytes([b]) for b in piece.encode("utf-8")) 
#piece.encode("utf-8")得到字节序列
#for loop 就是一个循环，转换所有的匹配到的字符
#bytes([b])是 b 转成一个单字节的 bytes 对象
#tuple()把单字节的bytes对象变成一个 tuple
            counts[token] += 1
    return counts
        
if __name__ == "__main__":  # 只有当这个文件被直接运行时才执行下面的代码；如果这个文件是被别的文件 import 进去当模块用，就不执行pytho
    result = _pretokenize("low low low", [])
    print(result)
    # 再测一下带特殊 token 的情况
    result2 = _pretokenize("low<|endoftext|>low", ["<|endoftext|>"])
    print(result2)
#PS D:\zlf\cs336\assignment1-basics-main\cs336_basics> python my_bpe.py
#Counter({(b' ', b'l', b'o', b'w'): 2, (b'l', b'o', b'w'): 1})
#Counter({(b'l', b'o', b'w'): 2})
#结果很符合，第一个把有空格和没空格的分开了