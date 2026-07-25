"""BPE Tokenizer 

训练阶段(train_bpe.py)产出两样东西:
- vocab:  dict[int, bytes]           token id -> 字节串
- merges: list[tuple[bytes, bytes]]  合并规则, 按"学出来的先后顺序"排列

本文件用这两样东西把任意文本转成 token id 序列(encode), 也能反过来还原(decode)。

核心思路:
- encode: 文本 -> 预分词 -> 每个 pre-token 从"单字节"开始, 按 merges 的顺序反复合并
          -> 查表把每个字节 token 换成 id
- decode: id -> 查表换回字节 -> 拼接 -> 按 UTF-8 解码成文本

关键数据结构(都在 __init__ 里建好):
- self.byte_to_id: dict[bytes, int]        vocab 的反向查表, 字节串 -> id
- self.ranks:      dict[tuple, int]        pair -> 优先级(第几个被学出来的, 越小越优先)
"""

import regex as re

# 和训练时用的是同一个正则, 保证 encode 的切分方式与训练一致。
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        """用训练好的 vocab 和 merges 构造一个 tokenizer。

        vocab:          dict[int, bytes]
        merges:         list[tuple[bytes, bytes]]
        special_tokens: list[str] 或 None
        """
        self.vocab = vocab
        self.merges = merges

        if special_tokens is None:
            self.special_tokens = []
        else:
            self.special_tokens = special_tokens

        # ---- 反向查表: 字节串 -> id ----
        # encode 的最后一步需要"给一个字节串, 查出它的 id", 所以把 vocab 反过来存一份。
        self.byte_to_id = {}
        for token_id in vocab:
            self.byte_to_id[vocab[token_id]] = token_id

        # ---- 合并规则的优先级表: pair -> rank ----
        # merges[0] 是最早学出来的, 优先级最高, 所以 rank = 0。
        # encode 时如果一个 word 里有多个可合并的 pair, 要先合并 rank 最小的那个。
        self.ranks = {}
        rank = 0
        while rank < len(merges):
            self.ranks[merges[rank]] = rank
            rank = rank + 1

        # ---- 特殊 token 相关 ----
        # 按长度从大到小排, 保证 "<|eot|><|eot|>" 这种更长的优先匹配。
        self.sorted_specials = sorted(self.special_tokens, key=len, reverse=True)

        # 用一个 set 方便快速判断"某段文本是不是特殊 token"。
        self.special_set = set(self.special_tokens)

        # 特殊 token 如果不在词表里, 也要能查到 id, 所以确保它们都在 byte_to_id 里。
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self.byte_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = tok_bytes
                self.byte_to_id[tok_bytes] = new_id

        # 缓存: pre-token(字节 tuple) -> id 列表。
        # 同一个词在语料里会反复出现, 算过一次就存下来, 避免重复计算。
        self.cache = {}

    # ------------------------------------------------------------------
    # 内部辅助函数
    # ------------------------------------------------------------------

    def _apply_merges(self, byte_list):
        """对单个 pre-token 应用 BPE 合并规则, 返回合并后的字节 token 列表。

        每一轮: 在当前所有相邻 pair 里, 找 rank 最小(最早学出来)的那个, 合并它。
        直到没有任何 pair 出现在 ranks 里为止。
        """
        while len(byte_list) >= 2:
            best_rank = None
            best_index = -1

            # 扫一遍所有相邻 pair, 找 rank 最小的。
            i = 0
            while i < len(byte_list) - 1:
                pair = (byte_list[i], byte_list[i + 1])

                if pair in self.ranks:
                    this_rank = self.ranks[pair]
                    if best_rank is None or this_rank < best_rank:
                        best_rank = this_rank
                        best_index = i

                i = i + 1

            # 一个可合并的 pair 都没有, 说明合并完了。
            if best_index == -1:
                break

            # 把 best_index 位置的两个 token 合并成一个。
            merged_token = byte_list[best_index] + byte_list[best_index + 1]

            new_list = []
            j = 0
            while j < len(byte_list):
                if j == best_index:
                    new_list.append(merged_token)
                    j = j + 2
                else:
                    new_list.append(byte_list[j])
                    j = j + 1

            byte_list = new_list

        return byte_list

    def _encode_pretoken(self, piece):
        """把一个 pre-token(字符串)编码成 id 列表。"""
        # 先拆成"单字节"的列表。
        byte_list = []
        for b in piece.encode("utf-8"):
            byte_list.append(bytes([b]))

        # 查缓存: 算过就直接返回。
        cache_key = tuple(byte_list)
        if cache_key in self.cache:
            return self.cache[cache_key]

        # 应用合并规则。
        merged_list = self._apply_merges(byte_list)

        # 把每个字节 token 换成 id。
        ids = []
        for token_bytes in merged_list:
            ids.append(self.byte_to_id[token_bytes])

        self.cache[cache_key] = ids
        return ids

    def _split_on_specials(self, text):
        """用特殊 token 切分文本, 但把特殊 token 本身也保留在结果里。

        例: "a<|eot|>b" -> ["a", "<|eot|>", "b"]
        """
        if not self.sorted_specials:
            return [text]

        escaped_specials = []
        for tok in self.sorted_specials:
            escaped_specials.append(re.escape(tok))

        # 外面套一层括号 () 是"捕获组"。re.split 遇到捕获组时,
        # 会把匹配到的分隔符也放进返回的列表里(而不是丢掉)。
        split_pat = "(" + "|".join(escaped_specials) + ")"
        return re.split(split_pat, text)

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def encode(self, text):
        """把一段文本编码成 token id 列表。"""
        ids = []

        for part in self._split_on_specials(text):
            if part == "":
                continue

            # 特殊 token 整体作为一个 token, 不参与预分词和合并。
            if part in self.special_set:
                ids.append(self.byte_to_id[part.encode("utf-8")])
                continue

            # 普通文本: 预分词, 再逐个 pre-token 做 BPE 合并。
            for match in re.finditer(PAT, part):
                piece = match.group()
                for token_id in self._encode_pretoken(piece):
                    ids.append(token_id)

        return ids

    def decode(self, ids):
        """把 token id 列表还原成文本。"""
        # 先把所有 id 对应的字节拼成一整串。
        # 注意不能逐个 id 单独解码: 一个中文字符可能被切成好几个 token,
        # 只有拼在一起才是合法的 UTF-8 序列。
        all_bytes = b""
        for token_id in ids:
            if token_id in self.vocab:
                all_bytes = all_bytes + self.vocab[token_id]

        # errors="replace": 遇到不合法的字节序列时用 U+FFFD 替代, 而不是直接报错。
        return all_bytes.decode("utf-8", errors="replace")

    def encode_iterable(self, iterable):
        """对一个可迭代对象(比如打开的文件)做流式编码, 逐个产出 token id。

        用途: 语料文件可能有几个 GB, 不能一次性读进内存。
        这个方法每次只处理一小块, 内存占用是常数级的。

        难点: 不能随便在任意位置切断文本, 否则切分结果会和"整体编码"不一致。
        例如 "\\n\\n" 是一个 pre-token, 若在两个换行之间切断就会变成两个 token。
        解决: 只在"前一个字符不是空白、当前字符是空白"的位置切断,
              这样空白串一定完整落在后半段里。
        """
        buffer = ""

        for chunk in iterable:
            buffer = buffer + chunk

            safe_end = self._find_safe_end(buffer)
            if safe_end > 0:
                for token_id in self.encode(buffer[:safe_end]):
                    yield token_id
                buffer = buffer[safe_end:]

        # 循环结束后, buffer 里剩下的部分一次性处理掉。
        for token_id in self.encode(buffer):
            yield token_id

    def _find_safe_end(self, buffer):
        """从后往前找一个可以安全切断的位置, 找不到返回 0。

        安全的位置 p 满足: buffer[p] 是空白字符, 而 buffer[p-1] 不是空白字符。
        这样保证 buffer[p:] 是从一段完整的空白开始的。
        """
        i = len(buffer) - 1
        while i >= 1:
            if buffer[i].isspace() and not buffer[i - 1].isspace():
                return i
            i = i - 1
        return 0
