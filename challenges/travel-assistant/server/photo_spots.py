"""出片打卡点：场景模板、攻略提取、链接与模型回复解析。"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote

from . import llm, share_links

BRIDGE_URL = "https://chat.deepseek.com/"
SCENE_LABELS = {
    "water": "水边", "landmark": "建筑地标", "street": "街区小巷", "park": "公园山野",
    "indoor": "室内展馆", "food": "美食", "night": "夜景", "generic": "城市漫步",
}
_SCENE_WORDS = (
    ("water", "江 河 湖 海 湾 岸 滩 湿地 溪 瀑布 码头 渡口 桥 池 泉 港 岛"),
    ("park", "公园 山 林 森 草原 步道 徒步 观景台 花园 植物园 绿道 湿地"),
    ("street", "街 巷 弄 胡同 路 道 集市 夜市 老城 里 坊 文创 广场"),
    ("food", "餐 饭 面 粉 小吃 甜品 烧烤 火锅 早茶 食堂 酒馆 酒吧 茶馆"),
    ("indoor", "馆 书店 咖啡 茶室 剧场 影院 商场 市集 展厅 博物 美术"),
    ("landmark", "塔 寺 庙 宫 堡 城墙 门 楼 阁 古镇 古城 遗址 教堂 地标 故居 会馆"),
    ("night", "夜景 灯 塔 天桥 天台 摩天"),
)
_SCENES: Dict[str, Dict[str, Any]] = {
    "water": {
        "spot_name": "水边出片位",
        "best_time": "日落前 40 分钟到日落后 20 分钟的蓝调时段，或清晨 6—8 点（水面最静）",
        "angle": "站到离水 2—3 米，机位压到胸口高度侧逆光拍人；纯风景用 1× 主摄平视",
        "composition": "水面占 2/3、天空留 1/3；用栏杆、台阶或灯柱当前景，别让地平线穿头",
        "tips": ["水面反光强时开 HDR，或手动压 0.5—0.7EV", "正午顶光容易黑脸，等云影或换到傍晚再来"],
        "props": ["浅色风衣", "透明伞"], "tags": ["倒影", "日落", "蓝调", "人像"],
    },
    "landmark": {
        "spot_name": "建筑机位", "best_time": "开门后 1 小时人最少；拍夜景在亮灯后 10—20 分钟",
        "angle": "站在 45° 斜侧并退到能收全轮廓的距离；手机可用 0.5× 广角，但别贴太近",
        "composition": "对称构图或借门洞、树枝框住主体，画面留一点天空，主体不要顶满",
        "tips": ["人多时连拍等一波空隙，比等空场更稳", "先拍一张大全景，再拍两处局部细节，选片更从容"],
        "props": ["亮色围巾", "小包"], "tags": ["建筑", "对称", "框景"],
    },
    "street": {
        "spot_name": "街拍机位", "best_time": "清晨 7—9 点或傍晚 16:30—18:00 的侧光；正午适合拍硬阴影",
        "angle": "贴着墙面或蹲到膝盖高度，沿街道纵深方向拍",
        "composition": "引导线构图，让路沿、招牌或电线指向远处；等一个走路的人做比例",
        "tips": ["逆光时点按人脸测光，再压暗一点保留高光", "别用数码变焦，走近两步画质更好"],
        "props": ["帆布包", "帽子"], "tags": ["街拍", "纵深", "生活感"],
    },
    "park": {
        "spot_name": "自然机位", "best_time": "日出后 1 小时或日落前 1 小时，光线最柔",
        "angle": "低机位仰拍树冠或山脊；拍人物用顺光侧脸",
        "composition": "前景枝叶 + 中景人物 + 远景山体，三层结构更耐看",
        "tips": ["手机人像模式适合虚化前景，主体别靠画面边缘", "阴天反而适合拍安静的氛国感大片"],
        "props": ["野餐垫", "草帽"], "tags": ["自然", "逆光", "氛围"],
    },
    "indoor": {
        "spot_name": "室内机位", "best_time": "开馆或开店后半小时，靠窗座位光线最好",
        "angle": "靠窗 45° 侧光拍人，别正对射灯；拍展品用平视高度",
        "composition": "大面积留白加窗光，把招牌、展签或书架当画面元素",
        "tips": ["一律关闪光灯，多数场馆也不允许", "室内偏黄时手动白平衡，或后期把色温调冷一点"],
        "props": ["书", "咖啡杯"], "tags": ["室内", "窗光", "氛围"],
    },
    "food": {
        "spot_name": "美食机位", "best_time": "上菜后 30 秒内拍，热气还在",
        "angle": "45° 俯拍最稳；拍汤面、三明治用平视拍横截面",
        "composition": "桌面留 1/3 空位放菜单或手，用筷子、勺子做前景",
        "tips": ["关闪光、靠近窗户，颜色最准", "先用原相机拍一张，再加滤镜"],
        "props": ["菜单", "筷子"], "tags": ["美食", "俯拍", "桌面"],
    },
    "night": {
        "spot_name": "夜景机位", "best_time": "日落后 20—40 分钟，天空还有蓝、灯光刚亮",
        "angle": "找天桥或高处平视楼群，避开正对强光源",
        "composition": "用道路或桥梁做引导线，天空留一点不要全黑",
        "tips": ["夜景模式手要稳，可以把手机靠在栏杆上", "ISO 已经很高时别再放大，宁可走近"],
        "props": ["小脚架"], "tags": ["夜景", "蓝调", "长曝光"],
    },
    "generic": {
        "spot_name": "城市出片位", "best_time": "上午 9—11 点或傍晚 16—18 点，光线角度舒服",
        "angle": "平视，把主体放在画面左或右三分之一处",
        "composition": "三分法加留白，别把主体放正中，画面里留一点街道元素",
        "tips": ["同一个位置换两个角度多拍几张再选", "背景杂乱时抬高手机俯拍，或用前景遮挡"],
        "props": ["随身小物"], "tags": ["城市", "随手拍"],
    },
}
_SENTENCE = re.compile(r"[。！？；\n]+")
_PHOTO_WORD = re.compile(r"出片|拍照|机位|打卡|取景|必拍|构图|光影|逆光|剪影|日落|蓝调|氛围感|网红|拍照点|手机拍")
_SUNSET = re.compile(r"日落|傍晚|黄昏|夕阳|蓝调|夜景")
_MORNING = re.compile(r"清晨|早上|早晨|日出|一早|上午")
_SPACES = re.compile(r"\s+")
_STREET_SUFFIX = re.compile(r"(街|巷|弄|胡同|路|坊|里|市场|夜市)$")
_PARK_SUFFIX = re.compile(r"(公园|植物园|花园|步道|绿道|山|森)$")


def classify(title: str = "", card_type: str = "", subtitle: str = "") -> str:
    text = f"{title or ''} {subtitle or ''}"
    plain = _SPACES.sub("", str(title or ""))
    if _STREET_SUFFIX.search(plain):
        return "street"
    if _PARK_SUFFIX.search(plain):
        return "park"
    for scene, words in _SCENE_WORDS:
        if any(word in text for word in words.split()):
            return scene
    if card_type == "meal":
        return "food"
    if card_type == "hotel":
        return "indoor"
    return "generic"


def _window_hint(day: Optional[int], windows: Iterable[Dict[str, Any]]) -> str:
    if day is None:
        return ""
    for window in windows or []:
        if int(window.get("day") or 0) == int(day):
            end = str(window.get("end") or "")
            if re.fullmatch(r"\d{1,2}:\d{2}", end) and end < "19:00":
                return f"（第 {day} 天的时间窗到 {end}，这个机位更适合傍晚单独再回来拍）"
    return ""


def _clean(text: Any, limit: int) -> str:
    value = _SPACES.sub(" ", str(text or "")).strip()
    return value[:limit]


def _clean_list(values: Any, limit: int, item_limit: int = 60) -> List[str]:
    if isinstance(values, str):
        values = re.split(r"[；;、,，/]|\n", values)
    if not isinstance(values, (list, tuple)):
        return []
    result = []
    for value in values:
        text = _clean(value, item_limit)
        if text and text not in result:
            result.append(text)
        if len(result) >= limit:
            break
    return result


def build_rule_spots(plan, cards: Iterable[Any], poi_by_card: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    windows = list(getattr(plan, "day_windows", None) or [])
    poi_by_card = poi_by_card or {}
    ordered = sorted(cards, key=lambda c: (getattr(c, "day", None) or 0, getattr(c, "slot_index", 0) or 0))
    spots: List[Dict[str, Any]] = []
    for card in ordered:
        scene = classify(getattr(card, "title", ""), getattr(card, "type", ""), getattr(card, "subtitle", ""))
        template = _SCENES[scene]
        day = getattr(card, "day", None)
        tips = list(template["tips"])
        for extra in (getattr(card, "tips", None) or [])[:1]:
            extra = _clean(extra, 80)
            if extra and extra not in tips:
                tips.append(extra)
        card_urls = [url for url in (getattr(card, "source_urls", None) or []) if isinstance(url, str)]
        card_urls = [url for url in card_urls if share_links.link_href(url)][:1]
        spots.append({
            "card_id": getattr(card, "card_id", None),
            "title": f"{_clean(getattr(card, 'title', ''), 30)}｜{template['spot_name']}",
            "scene": scene, "day": day, "poi_id": poi_by_card.get(getattr(card, "card_id", "") or ""),
            "lat": getattr(card, "lat", None), "lng": getattr(card, "lng", None),
            "best_time": template["best_time"] + _window_hint(day, windows),
            "angle": template["angle"], "composition": template["composition"],
            "tips": tips[:3], "props": template["props"],
            "tags": (template["tags"] + ([f"第{day}天"] if day else []))[:6],
            "source_urls": card_urls,
        })
    return spots


def source_spots(sources: Iterable[Dict[str, Any]], blocks: Iterable[Dict[str, Any]],
                 mentions: Iterable[Dict[str, Any]], limit: int = 12) -> List[Dict[str, Any]]:
    source_map = {source.get("source_id"): source for source in sources}
    names: Dict[str, List[str]] = {}
    for mention in mentions:
        name = _clean(mention.get("raw_name"), 30)
        if name:
            names.setdefault(mention.get("source_id") or "", []).append(name)
    spots: List[Dict[str, Any]] = []
    seen = set()
    for block in sorted(blocks, key=lambda b: b.get("order") or 0):
        text = str(block.get("normalized_text") or "")
        source_id = block.get("source_id") or ""
        if not text:
            continue
        for sentence in _SENTENCE.split(text):
            sentence = _clean(sentence, 180)
            if len(sentence) < 6 or not _PHOTO_WORD.search(sentence):
                continue
            place = next((name for name in names.get(source_id, []) if name in sentence), "")
            source = source_map.get(source_id) or {}
            if not place:
                place = _clean(source.get("title"), 16) or "攻略里的出片点"
            key = (place, _SPACES.sub("", sentence))
            if key in seen:
                continue
            seen.add(key)
            best_time = ""
            if _SUNSET.search(sentence):
                best_time = "攻略提到傍晚/日落：按日落后 20 分钟到场，蓝调只有十几分钟"
            elif _MORNING.search(sentence):
                best_time = "攻略提到清晨：日出后 1 小时人最少、光最柔"
            urls = [source.get("origin_url")] if isinstance(source.get("origin_url"), str) and source.get("origin_url", "").startswith("http") else []
            urls = [url for url in urls if not share_links.is_demo_url(url)]
            spots.append({
                "title": f"{place}｜攻略出片线索", "scene": classify(f"{place} {sentence}"),
                "best_time": best_time or "以素材描述的时段为准，出发前再确认天气和开放时间",
                "angle": "", "composition": sentence, "tips": [sentence], "props": [],
                "tags": ["攻略", "出片"] + (["日落"] if _SUNSET.search(sentence) else []),
                "source_urls": urls,
            })
            if len(spots) >= limit:
                return spots
    return spots


SEARCH_PLATFORM_LABELS = {"xiaohongshu": "小红书", "douyin": "抖音"}
_SEARCH_TEMPLATES = {
    "xiaohongshu": "https://www.xiaohongshu.com/search_result?keyword={keyword}",
    "douyin": "https://www.douyin.com/search/{keyword}",
}


def _field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def search_keyword(destination: str, title: str) -> str:
    city = _clean(destination, 12)
    place = _clean(title, 30)
    words = [word for word in (city, place) if word]
    return _clean(" ".join(words + ["拍照", "机位"]), 40)


def search_links(keyword: str) -> Dict[str, str]:
    encoded = quote(_clean(keyword, 40))
    return {platform: template.format(keyword=encoded) for platform, template in _SEARCH_TEMPLATES.items()}


def search_targets(destination: str, cards: Iterable[Any], limit: int = 20) -> List[Dict[str, Any]]:
    targets: List[Dict[str, Any]] = []
    seen = set()
    for card in cards:
        title = _clean(_field(card, "title"), 30)
        if not title or title in seen:
            continue
        seen.add(title)
        card_type = _clean(_field(card, "type"), 12)
        scene = classify(title, card_type)
        keyword = search_keyword(destination, title)
        targets.append({
            "card_id": _field(card, "card_id"), "title": title, "day": _field(card, "day"),
            "scene": scene, "scene_label": SCENE_LABELS.get(scene, SCENE_LABELS["generic"]),
            "keyword": keyword, "links": search_links(keyword),
        })
        if len(targets) >= limit:
            break
    return targets


def spot_from_link(item: Dict[str, Any], place: Optional[Dict[str, Any]] = None,
                   destination: str = "") -> Dict[str, Any]:
    place = place or {}
    platform = str(item.get("platform_name") or "笔记")
    note = _clean(item.get("note_id"), 32)
    place_title = _clean(_field(place, "title"), 30)
    title = _clean(item.get("title"), 60)
    if not title:
        title = f"{place_title or _clean(destination, 16) or '搜到的'}｜{platform}机位"
    elif place_title and place_title not in title:
        title = f"{place_title}｜{title}"
    origin = f"来源：{platform}" + (f" · 笔记 {note}" if note else "")
    return {
        "card_id": _field(place, "card_id"), "title": title[:60],
        "scene": classify(title, _clean(_field(place, "type"), 12)), "day": _field(place, "day"),
        "best_time": "", "angle": "", "composition": "",
        "tips": [f"{origin}。链接只记来源，正文没有读取：时段、机位、构图可以自己补，"
                 "或在「导入灵感」里贴正文后点「从攻略提取」。"],
        "props": [], "tags": [platform, "链接来源"], "source_urls": [str(item.get("url") or "")][:1],
    }


CAPTURE_SCRIPT = (
    "(function(){{var u=location.href;"
    "var t=(document.title||'').replace(/\\s*[-_－—]\\s*(小红书|抖音).*$/,'').slice(0,60);"
    "location.href={base}+\"?capture=\"+encodeURIComponent(u)+\"&title=\"+encodeURIComponent(t)"
    "+\"&plan=\"+encodeURIComponent({plan});}})()"
)
LIST_SCRIPT = (
    "(function(){{"
    "var seen={{}},out=[],P=/(xiaohongshu\\.com|xhslink\\.com|douyin\\.com|iesdouyin\\.com)/;"
    "var N=/(?:\\/explore\\/|\\/discovery\\/item\\/|\\/video\\/|\\/note\\/)([A-Za-z0-9]{{4,}})/;"
    "var as=document.querySelectorAll('a[href]');"
    "for(var i=0;i<as.length&&out.length<{limit};i++){{"
    "var a=as[i],h=a.href||'';if(!P.test(h))continue;var m=h.match(N);if(!m)continue;"
    "var id=m[1];if(seen[id])continue;seen[id]=1;"
    "var t=(a.getAttribute('aria-label')||a.title||a.textContent||'').replace(/\\s+/g,' ').trim();"
    "var img=a.querySelector('img');if(!t&&img)t=(img.getAttribute('alt')||'').trim();"
    "out.push({{url:h.split('?')[0],title:t.slice(0,60),note_id:id}});}}"
    "if(!out.length){{alert('这一页没找到小红书/抖音的笔记链接：请在搜索结果或笔记合集页里用，并先滚动到想收录的卡片。');return;}}"
    "location.href={base}+\"?captureList=\"+encodeURIComponent(JSON.stringify(out))"
    "+\"&plan=\"+encodeURIComponent({plan});}})()"
)


def capture_bookmarklet(base_url: str, plan_id: str, mode: str = "note") -> str:
    base = str(base_url or "").rstrip("/") + "/"
    template = LIST_SCRIPT if mode == "list" else CAPTURE_SCRIPT
    body = template.format(base=json.dumps(base, ensure_ascii=False),
                           plan=json.dumps(str(plan_id or ""), ensure_ascii=False), limit=12)
    return "javascript:" + body


def _place_lines(places: Iterable[Dict[str, Any]]) -> List[str]:
    lines = []
    for index, place in enumerate(places, start=1):
        scene = SCENE_LABELS.get(place.get("scene") or "generic", "城市漫步")
        day = place.get("day")
        suffix = f"（第{day}天）" if day else ""
        lines.append(f"{index}. {_clean(place.get('title') or place.get('name'), 40)}{suffix}，场景：{scene}")
    return lines


def bridge_prompt(destination: str, places: Iterable[Dict[str, Any]]) -> str:
    lines = [
        f"我在计划一趟{destination or '本地'}的旅行，需要到点就能照着拍的出片机位。", "", "地点清单：",
        *_place_lines(places), "", "要求：",
        "1. 只针对上面列出的地点，不要新增地点、不要编造门票或营业时间。",
        "2. 每个地点给：最佳时段、机位（站哪、多高、朝哪拍）、构图、两条能立刻照做的提示、穿搭/道具、风格标签。",
        "3. 中文，具体到可以执行；不确定的信息写「出发前确认」，不要猜。", "",
        "输出格式：只输出一个 JSON 数组，不要解释文字，不要 Markdown 代码块。字段如下：",
        '[{"title":"地点｜机位名","best_time":"最佳时段","angle":"机位与角度",'
        '"composition":"构图建议","tips":["提示1","提示2"],"props":["道具"],"tags":["风格"]}]',
    ]
    return "\n".join(lines)


_TITLE_KEYS = ("title", "标题", "name", "名称", "地点", "spot_name", "机位名称", "spot", "机位")
_TIME_KEYS = ("best_time", "time", "时段", "最佳时段", "时间")
_ANGLE_KEYS = ("angle", "机位", "角度", "机位角度")
_COMPOSE_KEYS = ("composition", "构图", "构图建议", "建议")
_TIPS_KEYS = ("tips", "提示", "建议", "注意")
_PROPS_KEYS = ("props", "道具", "穿搭")
_TAGS_KEYS = ("tags", "标签", "风格")


def _pick(item: Dict[str, Any], keys) -> Any:
    for key in keys:
        if item.get(key) not in (None, "", [], {}):
            return item[key]
    return ""


def normalize_bridge_items(items: Iterable[Any]) -> List[Dict[str, Any]]:
    spots = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = _clean(_pick(item, _TITLE_KEYS), 40)
        if not title:
            continue
        spots.append({
            "title": title,
            "best_time": _clean(_pick(item, _TIME_KEYS), 120),
            "angle": _clean(_pick(item, _ANGLE_KEYS), 160),
            "composition": _clean(_pick(item, _COMPOSE_KEYS), 240),
            "tips": _clean_list(_pick(item, _TIPS_KEYS), 3, 120),
            "props": _clean_list(_pick(item, _PROPS_KEYS), 4, 40),
            "tags": _clean_list(_pick(item, _TAGS_KEYS), 5, 20),
            "scene": classify(f"{title} {_clean(_pick(item, _COMPOSE_KEYS), 120)}"),
        })
        if len(spots) >= 20:
            break
    return spots


def _json_payload(raw: str) -> Any:
    import json

    blocks = re.findall(r"```(?:json)?\s*(.+?)```", raw, re.S) or [raw]
    decoder = json.JSONDecoder()
    for text in blocks + [raw]:
        for opener in "[{":
            for match in re.finditer(re.escape(opener), text):
                try:
                    value, _ = decoder.raw_decode(text, match.start())
                except ValueError:
                    continue
                if opener == "[" and isinstance(value, list):
                    return value
                if opener == "{" and isinstance(value, dict):
                    return value
    return None


def parse_bridge_spots(text: str) -> List[Dict[str, Any]]:
    raw = str(text or "")
    data = _json_payload(raw)
    if isinstance(data, dict) and _pick(data, _TITLE_KEYS):
        data = [data]
    if isinstance(data, dict):
        data = data.get("spots") or data.get("items") or data.get("data") or data.get("result")
    if isinstance(data, list):
        spots = normalize_bridge_items(data)
        if spots:
            return spots
    spots = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", line).strip()
        line = _clean(line, 140)
        if len(line) < 6 or line.endswith(("：", ":")):
            continue
        if any(word in line for word in ("输出格式", "JSON", "要求", "地点清单", "字段")):
            continue
        if "：" not in line and ":" not in line and not _PHOTO_WORD.search(line):
            continue
        title, _, rest = line.partition("：")
        if rest and len(title) <= 24:
            spots.append({"title": _clean(title, 40), "composition": _clean(rest, 240), "tips": [],
                          "props": [], "tags": [], "best_time": "", "angle": "", "scene": classify(line)})
        else:
            spots.append({"title": _clean(line, 40), "composition": line, "tips": [],
                          "props": [], "tags": [], "best_time": "", "angle": "", "scene": classify(line)})
        if len(spots) >= 20:
            break
    return spots


async def ai_spots(destination: str, places: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    if not places or llm.is_mock_llm():
        return None
    prompt = bridge_prompt(destination, places)
    try:
        answer = await llm.chat(
            [{"role": "system", "content": "你是旅行摄影向导。只输出 JSON，不输出解释。"},
             {"role": "user", "content": prompt}],
            temperature=0.4, max_tokens=1600,
        )
    except Exception:
        return None
    spots = parse_bridge_spots(answer)
    return spots or None
