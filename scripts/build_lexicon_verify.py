#!/usr/bin/env python3
"""Merge publicly scrapable Wu/Pujiang lexicon sources into one verify table.

Output:
  data/lexicon/dialect_lexicon_verify.csv  — full table for local native check
  data/lexicon/dialect_lexicon.csv         — same rows (compat with annotator docs)
  data/lexicon/SOURCES.md                  — source inventory
"""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicon"
OUT_VERIFY = LEX / "dialect_lexicon_verify.csv"
OUT_MAIN = LEX / "dialect_lexicon.csv"
OUT_SOURCES = LEX / "SOURCES.md"

# Cached web dumps (may be absent; script still works from hardcoded + existing CSV)
AGENT_TOOLS = Path("/home/catcatyu/.cursor/projects/mnt-g-Archive-Desktop/agent-tools")
WUU_HELP = AGENT_TOOLS / "a46f69a9-ac97-4a9d-99fd-7e94ef3c5dbe.txt"
JINHUA_WIKI = AGENT_TOOLS / "9cd751aa-7676-4b10-b0ae-5326cdb7b735.txt"
WUYU_ZI = Path("/tmp/wuyu_zi.md")
SWADESH = Path("/tmp/swadesh_wuu.lua")
SWADESH_CMN = Path("/tmp/swadesh_cmn.lua")

FIELDS = [
    "id",
    "surface",
    "benzi",
    "xundu",
    "pinyin_approx",
    "mandarin",
    "category",
    "region",
    "confidence",
    "source",
    "note",
    "verify_status",
    "local_ok",
    "local_note",
]


def row(
    surface,
    mandarin,
    *,
    benzi="",
    xundu="",
    pinyin="",
    category="other",
    region="吴语通用",
    confidence="medium",
    source="",
    note="",
):
    surface = (surface or "").strip()
    mandarin = (mandarin or "").strip()
    if not surface:
        return None
    return {
        "surface": surface,
        "benzi": (benzi or "").strip(),
        "xundu": (xundu or "").strip(),
        "pinyin_approx": (pinyin or "").strip(),
        "mandarin": mandarin,
        "category": category,
        "region": region,
        "confidence": confidence,
        "source": source,
        "note": note,
        "verify_status": "pending",
        "local_ok": "",
        "local_note": "",
    }


def add(bucket: OrderedDict, r: dict | None):
    if not r:
        return
    key = (r["surface"], r["mandarin"], r["source"])
    if key in bucket:
        return
    # also skip exact surface+mandarin if already present with same region preference
    soft = (r["surface"], r["mandarin"])
    for existing in bucket.values():
        if (existing["surface"], existing["mandarin"]) == soft and existing["source"] == r["source"]:
            return
    bucket[key] = r


# ---------- parsers ----------

def parse_md_tables(text: str):
    """Yield list-of-cells for markdown pipe tables."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if "|" in lines[i] and i + 1 < len(lines) and re.match(r"^\|?\s*-+", lines[i + 1]):
            header = [c.strip() for c in lines[i].strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and not re.match(r"^\|?\s*-+", lines[i]):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if cells and not all(x == "" for x in cells):
                    rows.append(cells)
                i += 1
            yield header, rows
        else:
            i += 1


def load_existing(bucket: OrderedDict):
    path = LEX / "dialect_lexicon_seed.csv"
    if not path.exists():
        path = LEX / "dialect_lexicon.csv"
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        content = "".join(line for line in f if not line.startswith("#"))
    reader = csv.DictReader(content.splitlines())
    for r in reader:
        surface = (r.get("surface") or "").strip()
        if not surface:
            continue
        conf = (r.get("confidence") or "medium").strip()
        src = (r.get("source") or "").strip()
        region = (r.get("region") or "").strip()
        if not region:
            region = "婺州参考"
            if "北部" in src or "上海" in src:
                region = "北部吴语参考"
            if "吴语" in src and "金华" not in src and "浦江" not in src:
                region = "吴语通用"
            if "金华" in src or "婺州" in src:
                region = "婺州参考"
            if "浦江" in src or "隐语" in src or "内涵探究" in src or "澎湃" in src:
                region = "浦江相关公开"
        add(
            bucket,
            row(
                surface,
                r.get("mandarin") or "",
                benzi=r.get("benzi") or "",
                xundu=r.get("xundu") or "",
                pinyin=r.get("pinyin_approx") or "",
                category=r.get("category") or "other",
                region=region,
                confidence=conf,
                source=src or "种子表",
                note=r.get("note") or "",
            ),
        )


def load_wuu_help(bucket: OrderedDict):
    if not WUU_HELP.exists():
        return
    text = WUU_HELP.read_text(encoding="utf-8", errors="ignore")
    src = "吴语维基 Help:用词指南"
    for header, rows in parse_md_tables(text):
        h = "".join(header)
        # feature char tables: 特征字 | 读音 | 解释
        if "特征字" in h or "特徵字" in h or "漢字" in h:
            # find columns
            def idx(*names):
                for n in names:
                    for i, c in enumerate(header):
                        if n in c:
                            return i
                return None

            i_surf = idx("特征字", "特徵字", "漢字", "吴语")
            i_py = idx("读音")
            i_mean = idx("解释", "现代标准汉语", "意思")
            i_ex = idx("例词", "例句")
            i_note = idx("备注", "区别")
            if i_surf is None:
                continue
            for cells in rows:
                if len(cells) <= i_surf:
                    continue
                surf = cells[i_surf]
                # skip broken rows / roman-only
                if not surf or re.fullmatch(r"[A-Za-z0-9\?\*\-\s,./]+", surf):
                    continue
                # sometimes multiple candidates separated by顿号/逗号 — keep first chunk as surface
                surf0 = re.split(r"[，,、/]", surf)[0].strip()
                surf0 = re.sub(r"[（(].*?[）)]", "", surf0).strip()
                if not surf0 or len(surf0) > 12:
                    continue
                meaning = cells[i_mean] if i_mean is not None and i_mean < len(cells) else ""
                py = cells[i_py] if i_py is not None and i_py < len(cells) else ""
                note = ""
                if i_ex is not None and i_ex < len(cells) and cells[i_ex]:
                    note = f"例：{cells[i_ex]}"
                if i_note is not None and i_note < len(cells) and cells[i_note]:
                    note = (note + "；" if note else "") + cells[i_note]
                cat = "other"
                if "代词" in text[max(0, text.find(surf) - 200) : text.find(surf) + 1]:
                    cat = "pronoun"
                add(
                    bucket,
                    row(
                        surf0,
                        meaning or "（待释义）",
                        benzi=surf0,
                        pinyin=py,
                        category=cat,
                        region="吴语通用",
                        confidence="medium",
                        source=src,
                        note=note[:200],
                    ),
                )
        # 普通闲话 | 吴语
        elif "普通闲话" in h and "吴语" in h:
            i_m = header.index("普通闲话") if "普通闲话" in header else 0
            i_w = header.index("吴语") if "吴语" in header else 1
            for cells in rows:
                if len(cells) <= max(i_m, i_w):
                    continue
                m, w = cells[i_m], cells[i_w]
                for part in re.split(r"[、，,]", w):
                    part = part.strip()
                    if part:
                        add(
                            bucket,
                            row(
                                part,
                                m,
                                category="function",
                                region="吴语通用",
                                confidence="medium",
                                source=src,
                            ),
                        )


def load_wuyu_zi(bucket: OrderedDict):
    path = WUYU_ZI if WUYU_ZI.exists() else None
    if not path:
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    src = "维基百科·吴语字"
    for header, rows in parse_md_tables(text):
        if not any("吴语字" in c or "吳語字" in c or "释义" in c for c in header):
            continue
        i_s = 0
        i_p = 1 if len(header) > 1 else None
        i_m = 2 if len(header) > 2 else 1
        for cells in rows:
            if len(cells) <= i_s:
                continue
            surf = cells[i_s].strip()
            if not surf:
                continue
            # take first form before 、
            surf0 = re.split(r"[、，,/]", surf)[0].strip()
            surf0 = re.sub(r"[（(].*?[）)]", "", surf0).strip()
            py = cells[i_p] if i_p is not None and i_p < len(cells) else ""
            meaning = cells[i_m] if i_m < len(cells) else ""
            # strip wiki links crudely
            meaning = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", meaning)
            add(
                bucket,
                row(
                    surf0,
                    meaning or "（待释义）",
                    benzi=surf0,
                    pinyin=py,
                    category="character",
                    region="北部吴语参考",
                    confidence="low",
                    source=src,
                    note="多为太湖片用字；浦江是否同用待核实",
                ),
            )


def load_jinhua(bucket: OrderedDict):
    """Hand-curated extraction from JinHua wiki vocabulary section + regex pairs."""
    src = "维基百科·金华话（词汇节）"
    region = "婺州参考"
    conf = "medium"

    pairs = [
        # pronouns / deixis
        ("我", "我", "pronoun"),
        ("我侬", "我", "pronoun"),
        ("我两", "我们", "pronoun"),
        ("尔", "你", "pronoun"),
        ("尔侬", "你", "pronoun"),
        ("尔两", "你们", "pronoun"),
        ("尔侬两", "你们", "pronoun"),
        ("𠍲", "他/她", "pronoun"),
        ("𠍲两", "他们", "pronoun"),
        ("格", "这", "demonstrative"),
        ("末", "那", "demonstrative"),
        ("哪", "哪", "interrogative"),
        # verbs
        ("望", "看", "verb"),
        ("落", "下（落车/落雨/落班）", "verb"),
        ("徛", "站立", "verb"),
        ("喫", "吃/喝/吸（烟）；吃药治（病）", "verb"),
        ("𨀤", "躺/倒", "verb"),
        ("讴", "叫/让/称为", "verb"),
        ("惊", "怕；吓", "verb"),
        ("射", "解大小便", "verb"),
        ("囥", "藏/存放；放/搁", "verb"),
        ("筛", "斟", "verb"),
        ("饲", "喂", "verb"),
        ("煠", "用较多开水煮", "verb"),
        # nouns
        ("堰", "挡水低坝；亦用于地名", "noun"),
        ("雩", "虹", "noun"),
        ("生世", "辈子", "noun"),
        ("生活", "工作（一义）", "noun"),
        ("暗槽", "抽屉", "noun"),
        ("落苏", "茄子", "noun"),
        ("蚕豆", "豌豆（金华义）", "noun"),
        ("佛豆", "蚕豆", "noun"),
        ("包萝", "玉米", "noun"),
        ("香荠", "荠菜", "noun"),
        ("天萝", "丝瓜", "noun"),
        ("蕃芋", "番薯", "noun"),
        ("芫荽", "香菜", "noun"),
        ("圈葱", "芹菜", "noun"),
        ("金瓜", "南瓜", "noun"),
        ("藤梨", "猕猴桃", "noun"),
        ("鼠耳", "鼠麴草", "noun"),
        ("朝日葵", "向日葵", "noun"),
        ("菠薐菜", "菠菜", "noun"),
        ("卵", "蛋", "noun"),
        ("八脚蟢", "蜘蛛", "noun"),
        ("蟢", "蜘蛛", "noun"),
        ("土狗", "蝼蛄", "noun"),
        ("圪宝", "蟾蜍", "noun"),
        ("圪蚤", "跳蚤", "noun"),
        ("抄牛", "天牛", "noun"),
        ("猴狲", "猴子", "noun"),
        ("芒蚣", "蜈蚣", "noun"),
        ("鳙鲢", "鳙鱼", "noun"),
        ("蚰蚰螺", "蜗牛", "noun"),
        ("鲳鯿鱼", "鲳鱼", "noun"),
        ("狗涴蝮", "蝮蛇", "noun"),
        ("煠饭", "剩米饭加水煮的稀饭", "noun"),
        ("年糖", "金华年节糖食总称", "noun"),
        ("冻米糖", "糯米年糖", "noun"),
        ("油麻糖", "芝麻年糖", "noun"),
        ("清明馃儿", "清明馃", "noun"),
        ("伯嚭", "爱吹牛说空话的人", "noun"),
        ("老货", "老汉/老头子（中性）", "noun"),
        ("老马儿", "老婆子", "noun"),
        ("母妈", "妈妈；岳母", "noun"),
        ("鬼王", "男孩子（含轻视）", "noun"),
        ("赖料", "无赖", "noun"),
        ("贼骨头", "贼", "noun"),
        ("廿", "二十", "numeral"),
        ("记", "下/会儿（量词）", "classifier"),
        ("爿", "间/片（店、地）", "classifier"),
        ("㽺", "差/不好", "adj"),
        ("细", "小；碎", "adj"),
        ("喫力", "费力；累", "adj"),
        ("推板", "差/欠缺", "adj"),
        ("罪过", "可怜", "adj"),
        ("倒灶", "倒霉/糟糕/穷", "adj"),
        ("木嘮嘮", "很多", "adj"),
        ("弗", "不", "negation"),
        ("未", "没有", "negation"),
        ("顶", "最", "adverb"),
        ("猛", "很（后置）", "adverb"),
        ("还正", "才/刚", "adverb"),
        ("顶对", "恰好", "adverb"),
        ("真当", "真的/确实", "adverb"),
        ("箇", "的", "particle"),
        ("罢", "了（事态变化）", "particle"),
        ("生", "似的/般", "particle"),
        ("添", "再/还（后置）", "adverb"),
        ("起", "先（后置）", "adverb"),
        ("外头", "外面", "noun"),
        ("溪头", "溪里/溪边一带", "noun"),
        ("店头", "店里", "noun"),
        ("夜头", "夜里", "noun"),
        ("手头", "手头/手边", "noun"),
        ("纸头", "纸", "noun"),
        ("鼻头", "鼻子", "noun"),
        ("鸡卵", "鸡蛋", "noun"),
    ]
    for s, m, c in pairs:
        add(
            bucket,
            row(
                s,
                m,
                benzi=s,
                category=c,
                region=region,
                confidence=conf,
                source=src,
                note="金华≠浦江；义永小片可能不同，务必本地核实",
            ),
        )

    # also scrape "词 /ipa/ 义" patterns if dump present
    if JINHUA_WIKI.exists():
        text = JINHUA_WIKI.read_text(encoding="utf-8", errors="ignore")
        # 落蘇 /loʔ.../茄子 style collapsed in tables — already covered by pairs
        for m in re.finditer(
            r"([一-龥𠀀-𪛗]{1,6})\s*/[^/]+/\s*([^\s|]+)",
            text,
        ):
            s, meaning = m.group(1), m.group(2)
            if meaning.startswith("例") or len(meaning) > 20:
                continue
            if meaning in {"看", "下", "站立"} or re.match(r"^[①②③]", meaning):
                continue
            add(
                bucket,
                row(
                    s,
                    meaning,
                    category="other",
                    region=region,
                    confidence="low",
                    source=src + "（自动摘录）",
                    note="自动正则摘录，易噪，优先人工核",
                ),
            )


def load_pujiang_specific(bucket: OrderedDict):
    src_slang = "抖音公开文案·浦江方言隐语"
    slang = [
        ("梅花脚", "狗", "脚印似梅花"),
        ("三只手", "小偷/扒手", ""),
        ("捋胡须", "打圆场/调解", ""),
        ("雌老虎", "泼辣刻薄的女人", ""),
        ("炒螺蛳", "任人摆布", "亦见他地方言异义，浦江义以本地为准"),
        ("打草席", "病倒卧床", ""),
        ("三脚猫", "略懂技能的人", ""),
        ("偷屙食", "打嗝", "字面粗俗"),
        ("风炉扇", "搬弄是非的人", "部分公开材料有列"),
    ]
    for s, m, note in slang:
        add(
            bucket,
            row(
                s,
                m,
                category="slang",
                region="浦江相关公开",
                confidence="high",
                source=src_slang,
                note=note,
            ),
        )

    src_paper = "澎湃新闻报道引《浦江方言集成》举例"
    for s in ["一摸讲斤", "八尺台板", "硬争头空", "崎坤歪口"]:
        add(
            bucket,
            row(
                s,
                "（待释义）",
                category="phrase",
                region="浦江相关公开",
                confidence="low",
                source=src_paper,
                note="报道仅列举，释义需查书或问本地人",
            ),
        )

    # 张益民《浦江方言内涵探究》目录可公开摘到的词条/俗语句
    src_book = "《浦江方言内涵探究》目录公开摘录（张益民，2013）"
    # (surface, mandarin_guess, note)
    toc_items = [
        ("海够", "（待释义；目录见「海与海够」）", "目录词条"),
        ("上炷头", "（待释义）", "与「炷灶下」对照"),
        ("炷灶下", "（待释义）", ""),
        ("狗瘪倒灶", "倒霉/糟糕一类（待核）", ""),
        ("危险", "危险（目录与「别里」对照）", "可能为方言说法对照章题"),
        ("别里", "（待释义）", ""),
        ("一只耳朵进一只耳朵出", "听过就忘", "俗语"),
        ("荤店", "（待释义；与酒店对照）", ""),
        ("活日轮", "（待释义）", "与「一撮兴」对照"),
        ("一撮兴", "（待释义）", ""),
        ("开价", "正月初五一类节俗说法（待核）", "目录「天上开价地上还价」"),
        ("借手", "左手", "目录「借（左）手钩刀」"),
        ("钩刀", "钩刀", ""),
        ("托疽看病", "（待释义；目录作托/寻疽/鬼看病）", "用字待核"),
        ("同年哥", "同年出生的男性朋友", ""),
        ("同年弟", "同年出生的弟弟辈朋友", ""),
        ("肠悔", "后悔（待核用字）", ""),
        ("乌青", "淤青（待核）", ""),
        ("轻口薄皮", "倒霉/嘴不硬一类（待核）", "目录与倒霉头并列"),
        ("倒霉头", "倒霉的人/倒霉事", ""),
        ("宽慢", "宽心/慢慢来一类（待核）", "与宽心对照"),
        ("倒摊", "倒灶/倒霉一类（待核）", "与倒灶对照"),
        ("倒灶", "倒霉/糟糕", "吴语亦常见"),
        ("少娘", "小姑娘/未婚女性（待核）", "与后生对照"),
        ("后生", "年轻人", ""),
        ("唱新闻", "说书聊天/讲新闻", ""),
        ("汤罐", "烧水锅具", "与饭罐对照"),
        ("饭罐", "饭锅一类", ""),
        ("眼睛孔浅", "目光短浅/眼红", ""),
        ("人情留一线", "人情留一线，日后好相见", "谚语截取"),
        ("乌珠甩石板", "硬碰硬", "目录「乌珠（龟）甩石板」"),
        ("硬碰硬", "硬碰硬", ""),
        ("学一行掼一行", "学一行丢一行，到老不在行", "谚语"),
        ("自靠自", "靠自己", "目录「自靠自背脊靠肚皮」"),
        ("背脊靠肚皮", "只能靠自己（待核）", ""),
        ("手勤永勿穷", "勤劳不会穷", "目录「手勤永勿穷」类"),
        ("弗挑担子弗晓得肩膀疼", "不亲历不知难", "谚语"),
        ("弗爬山路弗晓得砍柴难", "不亲历不知难", "谚语"),
        ("人有良心狗勿食屙", "有良心才像人（粗俗谚语）", ""),
        ("认理勿认人", "认理不认人", ""),
        ("帮理勿帮亲", "帮理不帮亲", ""),
        ("高兴过头跌破钵头", "得意忘形会出事", "谚语"),
        ("不懂装懂永世饭桶", "不懂装懂没出息", "谚语"),
        ("欺人不为强让人不为弱", "欺人非强、让人非弱", "目录「吸」注为弱"),
        ("亲戚篮对篮邻舍碗对碗", "亲邻礼尚往来", "谚语"),
        ("轻轻讲重重听", "说话轻、听话重", ""),
        ("桑树从小扼小依从小教", "教育要从小学", "谚语；「依」=孩子待核"),
        ("靠山山会倒靠水水会燥", "靠山靠水都不可靠", "谚语"),
        ("好吃懒做的癞头", "好吃懒做的人", ""),
        ("口嘴甜一甜抵过一石田", "嘴甜很值钱", "谚语"),
        ("狐狸想食鸡当面笑嘻嘻", "笑里藏刀", "谚语"),
        ("见人说人话见鬼说鬼话", "见风使舵", ""),
        ("一好两好大家好", "大家好才好", ""),
        ("近殿欺佛", "近庙欺神一类", ""),
        ("讲你好勿要笑讲你不好勿要趵", "褒贬都别失态", "「趵」字待核"),
        ("勤田头有谷勤栏头有肉", "勤劳有收成", ""),
        ("三哥四弟一条心门前黄土变成金", "齐心能致富", ""),
        ("若要窍问三老", "不懂就问老人", ""),
        ("利不可赚尽势不可用尽福不可享尽", "凡事留余地", ""),
        ("坐食山也空", "坐吃山空", ""),
    ]
    for s, m, note in toc_items:
        add(
            bucket,
            row(
                s,
                m,
                category="proverb" if ("谚语" in note or len(s) >= 6) else "phrase",
                region="浦江相关公开",
                confidence="medium" if "待" not in m else "low",
                source=src_book,
                note=note,
            ),
        )


def _parse_swadesh_lua(path: Path) -> dict[int, list[str]]:
    """Parse Module:Swadesh/data/* lua into {index: [terms]}."""
    out: dict[int, list[str]] = {}
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8", errors="ignore")
    for m in re.finditer(r"m\[(\d+)\]\s*=\s*\{(.*?)\n(?=m\[|\Z)", text, re.S):
        idx = int(m.group(1))
        body = m.group(2)
        terms = []
        for t in re.finditer(r'term\s*=\s*"([^"]+)"', body):
            term = t.group(1).split("//")[0].strip()
            if term:
                terms.append(term)
        if terms:
            out[idx] = terms
    return out


def load_swadesh(bucket: OrderedDict):
    wuu = _parse_swadesh_lua(SWADESH)
    cmn = _parse_swadesh_lua(SWADESH_CMN)
    if not wuu:
        return
    src = "维基词典·斯氏核心词/吴语（上海话）"
    for idx, terms in sorted(wuu.items()):
        gloss = " / ".join(cmn.get(idx, [])) or f"（斯氏核心词#{idx}）"
        for term in terms:
            if not term or len(term) > 12:
                continue
            add(
                bucket,
                row(
                    term,
                    gloss,
                    category="swadesh",
                    region="北部吴语参考",
                    confidence="low",
                    source=src,
                    note=f"上海话核心词#{idx}，仅作北部吴语对照，非浦江",
                ),
            )


def write_outputs(bucket: OrderedDict):
    rows = list(bucket.values())

    # prefer higher-priority region when sorting for humans
    region_rank = {
        "浦江相关公开": 0,
        "婺州参考": 1,
        "吴语通用": 2,
        "北部吴语参考": 3,
    }
    rows.sort(
        key=lambda r: (
            region_rank.get(r["region"], 9),
            r["category"],
            r["surface"],
        )
    )

    for i, r in enumerate(rows, 1):
        r["id"] = f"L{i:04d}"

    LEX.mkdir(parents=True, exist_ok=True)

    with OUT_VERIFY.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})

    # main lexicon without verify helper cols (keep annotator-friendly)
    main_fields = [
        "surface",
        "benzi",
        "xundu",
        "pinyin_approx",
        "mandarin",
        "category",
        "confidence",
        "source",
        "note",
        "region",
    ]
    header_comment = """# 浦江话用字/词汇对照表（公开网络来源合集·待本地核实）
#
# 完整核实表见 dialect_lexicon_verify.csv（含 verify_status / local_ok / local_note）
# region: 浦江相关公开 | 婺州参考 | 吴语通用 | 北部吴语参考
# 不能替代《浙江方言资源典藏·浦江》《浦江方言集成》《吴语婺州方言研究》纸书。
#
"""
    with OUT_MAIN.open("w", encoding="utf-8", newline="") as f:
        f.write(header_comment)
        w = csv.DictWriter(f, fieldnames=main_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in main_fields})

    # stats
    from collections import Counter

    rc = Counter(r["region"] for r in rows)
    cc = Counter(r["confidence"] for r in rows)

    sources_md = f"""# 词表公开来源清单（本机核实用）

生成脚本：`scripts/build_lexicon_verify.py`  
主核实文件：**`dialect_lexicon_verify.csv`**（共 **{len(rows)}** 条）

## 条数统计

| region | 条数 |
|--------|------|
"""
    for k, v in sorted(rc.items(), key=lambda x: -x[1]):
        sources_md += f"| {k} | {v} |\n"
    sources_md += "\n| confidence | 条数 |\n|--------|------|\n"
    for k, v in sorted(cc.items()):
        sources_md += f"| {k} | {v} |\n"

    sources_md += """
## 已纳入的公开来源

| 来源 | 性质 | 表内 region |
|------|------|-------------|
| 抖音公开文案「浦江方言隐语」 | 浦江隐语约 8–9 条 | 浦江相关公开 |
| 澎湃《望乡》报道引孙善明举例 | 4 条词形，无释义 | 浦江相关公开 |
| 《浦江方言内涵探究》目录公开摘录 | 俗语/词条题名，多无完整释义 | 浦江相关公开 |
| 维基百科「金华话」词汇节 | 婺州片近缘，**≠浦江定稿** | 婺州参考 |
| 吴语维基 Help:用词指南 | 吴语通用用字建议 | 吴语通用 |
| 维基百科「吴语字」 | 多为太湖片正字表 | 北部吴语参考 |
| 维基词典斯氏核心词·上海话 | 核心词对照 | 北部吴语参考 |
| 项目既有种子表 | 早期手工整理 | 混合 |

## 网上**没有**公开全文的大表（勿指望下载）

- 《浦江方言集成》（孙善明，报道称约 4300+ 词条）
- 《浙江方言资源典藏·浦江》（约 1200 词 + 千字字音，纸书/二维码）
- 《吴语婺州方言研究》（含浦江点，600 词对照）
- 钟德来「浦江方言俚语」、洪信焕《浦江俗语方言》（民间纸质/旧书）

## 本地人怎么填

打开 `dialect_lexicon_verify.csv`：

1. `local_ok`：填 `y`（浦江也这么说）/ `n`（浦江不这么说）/ `?`（不确定）
2. `local_note`：正确说法、本字、读音、是否只某乡镇说
3. 改完后把 `verify_status` 从 `pending` 改成 `checked`

优先核：**浦江相关公开** 与 **婺州参考**；北部吴语条目大量仅作对照。
"""
    OUT_SOURCES.write_text(sources_md, encoding="utf-8")
    print(f"wrote {OUT_VERIFY} ({len(rows)} rows)")
    print(f"wrote {OUT_MAIN}")
    print(f"wrote {OUT_SOURCES}")
    print("region:", dict(rc))
    print("confidence:", dict(cc))


def main():
    bucket: OrderedDict = OrderedDict()
    load_existing(bucket)
    load_pujiang_specific(bucket)
    load_jinhua(bucket)
    load_wuu_help(bucket)
    load_wuyu_zi(bucket)
    load_swadesh(bucket)
    write_outputs(bucket)


if __name__ == "__main__":
    main()
