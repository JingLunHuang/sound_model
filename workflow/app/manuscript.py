"""將原稿規劃成朗讀段落，標記重複詞的語氣、詞界及句間停頓。"""

import ctypes
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache


PUNCTUATION = re.compile(r"(?:[。！？；，：、!?;]|(?<!\d)[.,:](?!\d)|——)+[」』）”’]*")
HAN_RUN = re.compile(r"[\u3400-\u9fff]+")
STOP_WORDS = {"各位", "我們", "我們的", "他們", "你的", "大家", "這個", "這些", "一個", "兩個", "以及", "還有", "什麼",
              "到底", "並且", "懂得", "沒有"}
WEAK = "，、,"
SENTENCE = "。？！.!?"


def normalize_text(text):
    """產生校對用的可比較字串。分段及合成仍持有原稿字串。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    convert = ctypes.windll.kernel32.LCMapStringEx
    mode = 0x02000000  # LCMAP_SIMPLIFIED_CHINESE
    size = convert("zh-CN", mode, text, -1, None, 0, None, None, 0)
    target = ctypes.create_unicode_buffer(size)
    if not size or not convert("zh-CN", mode, text, -1, target, size, None, None, 0):
        raise ValueError("Windows Chinese script normalization failed")
    return "".join(char for char in target.value if unicodedata.category(char)[0] in "LN")


@lru_cache(maxsize=1)
def pronunciation_tools():
    from pypinyin import Style, lazy_pinyin
    from pypinyin.phrases_dict import phrases_dict

    return Style, lazy_pinyin, phrases_dict


def spoken_length(text):
    return sum(char.isalnum() for char in text)


@lru_cache(maxsize=1)
def lexical_tokenizer():
    import jieba

    jieba.setLogLevel(30)
    return jieba.Tokenizer()


def last_mark(text):
    return text.rstrip("」』”’）\"' \t")[-1:]


def format_script(text):
    section, paragraphs = 1, []
    lines = []
    for line in (*text.splitlines(), ""):
        line = line.strip()
        heading = re.match(r"^#{1,6}\s+", line)
        if not line or heading:
            if lines:
                body = re.sub(r"\*\*(.+?)\*\*|`([^`]+)`", lambda match: match[1] or match[2], " ".join(lines))
                if spoken_length(body):
                    paragraphs.append((section, body))
                lines.clear()
            if heading and paragraphs:
                section += 1
        else:
            lines.append(line)
    return paragraphs


def long_row_parts(text, limit=51):
    _, _, words = pronunciation_tools()
    while spoken_length(text) > limit:
        positions = [index for index, char in enumerate(text) if char.isalnum()]
        choices = [positions[count] for count in range(limit - 10, limit + 1)
                   if not (text[positions[count] - 1:positions[count] + 1].isascii()
                           and text[positions[count] - 1:positions[count] + 1].isalnum())]
        if not choices:
            choices = [positions[limit]]

        def boundary_cost(index):
            joined = normalize_text(text[max(0, index - 3):index + 3])
            middle = len(normalize_text(text[max(0, index - 3):index]))
            crosses_word = any(joined[first:last] in words for first in range(middle)
                               for last in range(middle + 1, min(len(joined), first + 4) + 1))
            return crosses_word and not text[index - 1].isspace(), -index

        cut = min(choices, key=boundary_cost)
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def group_paragraph(rows):
    """在字數上限內合併同段相鄰短句，優先保留自然的句界。"""
    size = len(rows)
    costs = [0.0] + [float("inf")] * size
    boundaries = [0] * (size + 1)
    for stop in range(1, size + 1):
        count = 0
        for start in range(stop - 1, -1, -1):
            count += rows[start]["chars"]
            if count > 53:
                break
            boundary_cost = 0.70 if start and rows[start - 1]["gap_after_s"] < 0.2 else 0
            length_cost = 0.20 * ((count - 34) / 25) ** 2
            score = costs[start] + 1 + boundary_cost + length_cost
            if score < costs[stop]:
                costs[stop], boundaries[stop] = score, start
    groups = []
    while size:
        start = boundaries[size]
        groups.append(rows[start:size])
        size = start
    return groups[::-1]


def split_retry(group):
    text = group["text"].replace("「", "").replace("」", "").replace("——", "，")
    count = lambda part: sum(ch.isalnum() for ch in part)
    if group["chars"] < 27:
        return [text]
    breaks = [mark.end() for mark in re.finditer(r"[。！？；，]", text)]
    breaks = [cut for cut in breaks if min(count(text[:cut]), count(text[cut:])) >= 12]
    if not breaks:
        return [text]
    cut = min(breaks, key=lambda i: abs(group["chars"] / 2 - count(text[:i])))
    return [text[:cut], text[cut:]]


def prepare_groups(text):
    """依原稿順序回傳合成句段，每段附有原文、章節、字數和重音位置。"""
    paragraphs = format_script(text)
    if not paragraphs:
        raise ValueError("講稿沒有可朗讀的正文。Markdown 標題只用來標記章節。")
    # 將簡短的結語接在前段，避免「謝謝大家」前留下過長空白。
    closing = re.match(r"^(?:謝謝|谢谢|多謝|多谢|感謝|感谢|再見|再见|晚安|下次見|下次见)", paragraphs[-1][1])
    if len(paragraphs) >= 2 and paragraphs[-1][0] == paragraphs[-2][0] and closing and spoken_length(paragraphs[-1][1]) <= 6:
        section, last = paragraphs.pop()
        paragraphs[-1] = (section, paragraphs[-1][1] + " " + last)
    groups = []
    for paragraph, (section, body) in enumerate(paragraphs, 1):
        rows, start = [], 0
        for end in sorted({*(mark.end() for mark in PUNCTUATION.finditer(body)), len(body)}):
            part = body[start:end].strip()
            start = end
            if not spoken_length(part):
                if rows:
                    rows[-1]["text"] += part
                continue
            for chunk in long_row_parts(part):
                mark = last_mark(chunk)
                gap = .30 if mark in SENTENCE else .24 if mark in "；;：:" else .10
                rows.append({"text": chunk, "chars": spoken_length(chunk), "section": section,
                             "paragraph": paragraph, "gap_after_s": gap})
        batch = []
        for adjacent in group_paragraph(rows):
            line = "".join(row["text"] for row in adjacent)
            batch.append({"id": len(groups) + len(batch) + 1, "rows": adjacent, "text": line,
                          "section": section, "chars": len(normalize_text(line)), "focus": []})
        if normalize_text(body) != normalize_text("".join(group["text"] for group in batch)):
            raise ValueError("分句後的字詞與講稿不一致。")
        plan_focus(batch)
        groups.extend(batch)
    if not groups:
        raise ValueError("講稿沒有可朗讀的句子。")
    return groups


def plan_focus(groups):
    """依同詞出現的位置、否定、提問和轉折，安排音高、時長及音量。"""
    tokenizer = lexical_tokenizer()
    all_words = defaultdict(list)
    lexical_spans = {}
    used = set()
    for group in groups:
        locations = []
        for run in HAN_RUN.finditer(group["text"]):
            simplified = normalize_text(run[0])
            if len(simplified) != len(run[0]):
                continue
            for _, start, stop in tokenizer.tokenize(simplified, mode="search", HMM=False):
                word = run[0][start:stop]
                if 2 <= len(word) <= 4 and word not in STOP_WORDS:
                    offset = run.start() + start
                    all_words[word].append((group, offset))
                    locations.append((offset, word))
        lexical_spans[group["id"]] = sorted(locations)

    repeated = [(word, locations) for word, locations in all_words.items() if len(locations) >= 2]
    repeated.sort(key=lambda entry: (-len(entry[0]), -len(entry[1])))
    selected = 0
    for word, locations in repeated:
        cells = {(group["id"], offset + index) for group, offset in locations for index in range(len(word))}
        if cells & used or any(len(group["focus"]) >= 4 for group, _ in locations):
            continue
        for sequence, (group, offset) in enumerate(locations[:4]):
            prefix = group["text"][max(0, offset - 13):offset]
            occurrence = normalize_text(group["text"][:offset]).count(normalize_text(word))
            recast = re.search(r"(?:而是|真正|反而|卻)[^，。；？]{0,8}$", prefix) is not None
            understated = prefix.endswith(("不", "不是", "不懂得")) or (sequence > 0 and not recast)
            if understated:
                role, pitch, stretch, gain = "承接或否定中的重複詞輕帶", -.37, .96, -.30
            else:
                role, pitch, stretch, gain = "新資訊或對比重點", .60, 1.105, .46
            group["focus"].append((word, occurrence, pitch, stretch, gain, role))
        used.update(cells)
        selected += 1
        if selected >= 3:
            break

    for group in groups:
        for mark in re.finditer(r"結果呢|為什麼|到底在哪裡|怎麼做|怎麼走|怎麼辦|何去何從", group["text"]):
            cells = {(group["id"], index) for index in range(mark.start(), mark.end())}
            if cells & used or len(group["focus"]) >= 4:
                continue
            word = mark[0]
            local = group["text"][:mark.start()].count(word)
            group["focus"].append((word, local, .35, 1.08, .28, "提問或轉折前帶出焦點"))
            used.update(cells)
        for contrast in re.finditer(r"(?:而是|然而|反而|但是|卻|真正)[，, ]*", group["text"]):
            if len(group["focus"]) >= 4:
                break
            for offset, word in lexical_spans[group["id"]]:
                if not contrast.end() <= offset <= contrast.end() + 5:
                    continue
                if PUNCTUATION.search(group["text"][contrast.end():offset]):
                    continue
                cells = {(group["id"], index) for index in range(offset, offset + len(word))}
                if cells & used:
                    continue
                local = normalize_text(group["text"][:offset]).count(normalize_text(word))
                group["focus"].append((word, local, .43, 1.085, .30, "轉折後提出新的重點"))
                used.update(cells)
                break


def continuation_gap(group, following, cadence):
    """依問句、標點及跨段關係，傳回兩個已合成句段之間的目標停頓秒數。"""
    mark = last_mark(group["text"])
    question = mark in "？?"
    if group["section"] != following["section"]:
        return cadence["section_s"]
    if group["rows"][-1]["paragraph"] != following["rows"][0]["paragraph"]:
        return cadence["paragraph_s"] * (1.08 if question else 1.)
    if question:
        return cadence["sentence_s"] * 1.19
    if mark in SENTENCE:
        return cadence["sentence_s"]
    if mark in "；;：:":
        return (cadence["clause_s"] + cadence["sentence_s"]) / 2
    return cadence["clause_s"] if mark in WEAK else cadence["within_phrase_s"] * .73
