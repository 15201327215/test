"""
地理位置评分模块（重写版）
统一入参 (school_major, user_input, context)，出参 0–100。
- 结构化解析用户偏好（家乡、线级、南北方、离家近、气候等），规则打分各维度加权汇总，显著拉开区分度。
- 可选：启用 LLM 时用大模型综合评估一次，结果缓存复用。
"""
from typing import Dict, Any, List, Optional, Tuple
import os
import importlib.util
import logging

from models.school_major import SchoolMajor
from models.user_input import UserInput

logger = logging.getLogger(__name__)

def _load_geo_model(path_override: Optional[str] = None):
    _parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _path = path_override or os.environ.get("GEO_MODEL_PATH") or os.path.join(_parent, "地理评分模型(5).py")
    if not os.path.isfile(_path):
        logger.warning("地理评分模型文件不存在: %s，将使用兜底规则", _path)
        return None
    try:
        spec = importlib.util.spec_from_file_location("geo_model", _path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        logger.info("地理评分模型已加载: %s", _path)
        return mod
    except Exception as e:
        logger.warning("加载地理评分模型失败: %s，将使用兜底规则", e, exc_info=True)
        return None

_GEO = _load_geo_model()

def get_physical_distance(city1: str, city2: str) -> float:
    if _GEO and hasattr(_GEO, "get_physical_distance"):
        try:
            return _GEO.get_physical_distance(city1, city2)
        except Exception as e:
            logger.debug("get_physical_distance 调用失败: %s", e)
    # 兜底：简单同省判断
    if city1 and city2:
        # 尝试从城市名提取省份（简单启发式）
        for prov, capital in PROVINCE_CAPITAL.items():
            if capital in city1 or capital in city2:
                if capital in city1 and capital in city2:
                    return 0.0
                return 200.0
    return 9999.0

def get_city_tier(city_name: str) -> str:
    if _GEO and hasattr(_GEO, "get_city_tier"):
        try:
            return _GEO.get_city_tier(city_name)
        except Exception as e:
            logger.debug("get_city_tier 调用失败: %s", e)
    # 兜底：基于常见城市名判断线级（支持「北京市」「上海市」等带市后缀及包含关系）
    tier1 = ["北京", "上海", "广州", "深圳"]
    tier1_5 = ["杭州", "南京", "成都", "武汉", "西安", "天津", "苏州", "郑州", "重庆", "长沙", "东莞", "佛山", "宁波", "青岛", "无锡", "合肥", "大连", "厦门"]
    tier2 = ["济南", "福州", "石家庄", "哈尔滨", "长春", "沈阳", "南昌", "昆明", "太原", "贵阳", "南宁", "海口", "兰州", "银川", "西宁", "呼和浩特", "乌鲁木齐", "拉萨"]
    city_clean = str(city_name).strip()
    if any(t in city_clean or city_clean == t for t in tier1):
        return "一线"
    if any(t in city_clean or city_clean == t for t in tier1_5):
        return "新一线"
    if any(t in city_clean or city_clean == t for t in tier2):
        return "二线"
    return "三四线"

# 城市名别名：学校数据常用简写 -> 地理模型中的键名
CITY_ALIASES: Dict[str, str] = {
    "延边": "延边朝鲜族自治州", "大兴安岭": "大兴安岭地区", "恩施": "恩施土家族苗族自治州",
    "湘西": "湘西土家族苗族自治州", "黔西南": "黔西南布依族苗族自治州", "黔东南": "黔东南苗族侗族自治州", "黔南": "黔南布依族苗族自治州",
    "楚雄": "楚雄彝族自治州", "红河": "红河哈尼族彝族自治州", "文山": "文山壮族苗族自治州", "西双版纳": "西双版纳傣族自治州",
    "大理": "大理白族自治州", "德宏": "德宏傣族景颇族自治州", "怒江": "怒江傈僳族自治州", "迪庆": "迪庆藏族自治州",
    "阿里": "阿里地区", "吐鲁番": "吐鲁番地区", "哈密": "哈密地区", "临夏": "临夏回族自治州", "甘南": "甘南藏族自治州",
    "海北": "海北藏族自治州", "黄南": "黄南藏族自治州", "海南": "海南藏族自治州", "果洛": "果洛藏族自治州", "玉树": "玉树藏族自治州", "海西": "海西蒙古族藏族自治州",
    "阿坝": "阿坝藏族羌族自治州", "甘孜": "甘孜藏族自治州", "凉山": "凉山彝族自治州",
}

PROVINCE_CAPITAL: Dict[str, str] = {
    "北京": "北京", "上海": "上海", "天津": "天津", "重庆": "重庆",
    "辽宁": "沈阳", "吉林": "长春", "黑龙江": "哈尔滨", "河北": "石家庄", "山西": "太原", "山东": "济南",
    "江苏": "南京", "浙江": "杭州", "安徽": "合肥", "福建": "福州", "江西": "南昌", "河南": "郑州",
    "湖北": "武汉", "湖南": "长沙", "广东": "广州", "海南": "海口", "四川": "成都", "贵州": "贵阳",
    "云南": "昆明", "陕西": "西安", "甘肃": "兰州", "青海": "西宁", "台湾": "台北",
    "内蒙古": "呼和浩特", "广西": "南宁", "西藏": "拉萨", "宁夏": "银川", "新疆": "乌鲁木齐",
}

# 城市线级打分矩阵：用户偏好线级 -> 学校所在线级的得分 (0-100)，用于强区分
TIER_SCORE_MATRIX: Dict[str, Dict[str, float]] = {
    "一线":   {"一线": 100, "新一线": 88, "二线": 68, "三四线": 38},
    "新一线": {"一线": 82, "新一线": 98, "二线": 78, "三四线": 45},
    "二线":   {"一线": 72, "新一线": 80, "二线": 100, "三四线": 62},
    "三线":   {"一线": 55, "新一线": 62, "二线": 78, "三四线": 95},
}

def _resolve_city(city: Optional[str]) -> Optional[str]:
    if not city or not str(city).strip():
        return None
    c = str(city).strip()
    return CITY_ALIASES.get(c, c)


def _build_user_location_preference(user_input: UserInput) -> Dict[str, Any]:
    """从 user_input 与 csv_data 构建结构化地理位置偏好，供规则打分与 LLM 摘要使用。"""
    cities_pref = getattr(user_input.preferences, "cities", None) or []
    csv_data = getattr(user_input, "csv_data", None) or {}
    province = (getattr(user_input, "province", None) or "").strip()
    home_city = (csv_data.get("home_city") or "").strip() or PROVINCE_CAPITAL.get(province, "武汉")
    home_city = _resolve_city(home_city) or home_city

    pref_tier = (csv_data.get("pref_tier") or "").strip()
    if not pref_tier:
        for t in ("一线", "二线", "三线"):
            if t in cities_pref:
                pref_tier = t
                break
    pref_tier = pref_tier or "一线"
    if pref_tier not in TIER_SCORE_MATRIX:
        pref_tier = "一线"

    prefer_south = "南方" in cities_pref
    prefer_north = "北方" in cities_pref
    prefer_near_home = "离家较近" in cities_pref or "本省" in cities_pref
    prefer_climate = "气候舒适" in cities_pref
    prefer_same_province = "本省" in cities_pref

    return {
        "home_city": home_city,
        "home_province": province,
        "pref_tier": pref_tier,
        "prefer_south": prefer_south,
        "prefer_north": prefer_north,
        "prefer_near_home": prefer_near_home,
        "prefer_climate": prefer_climate,
        "prefer_same_province": prefer_same_province,
        "cities_raw": cities_pref,
    }


def _user_pref_summary_for_llm(pref: Dict[str, Any]) -> str:
    """生成供 LLM 使用的简短偏好描述。"""
    parts = [f"家乡/常住地：{pref.get('home_city') or '未填'}", f"偏好城市线级：{pref.get('pref_tier') or '一线'}"]
    if pref.get("prefer_south"):
        parts.append("倾向南方城市")
    if pref.get("prefer_north"):
        parts.append("倾向北方城市")
    if pref.get("prefer_near_home"):
        parts.append("希望离家较近")
    if pref.get("prefer_same_province"):
        parts.append("希望留在本省")
    if pref.get("prefer_climate"):
        parts.append("希望气候舒适")
    if not (pref.get("prefer_south") or pref.get("prefer_north") or pref.get("prefer_near_home") or pref.get("prefer_same_province") or pref.get("prefer_climate")):
        parts.append("无明确区位偏好")
    return "；".join(parts)


def _rule_based_location_score(
    school_city: str,
    pref: Dict[str, Any],
) -> Tuple[float, str]:
    """
    规则打分：距离、线级、南北方、气候 四维加权，显著拉开区分度。
    返回 (0-100 分, 一句话理由)。
    """
    city = _resolve_city(school_city) or school_city or ""
    if not city:
        return 50.0, "学校城市信息缺失"

    home_city = pref.get("home_city") or ""
    pref_tier = pref.get("pref_tier") or "一线"
    prefer_south = pref.get("prefer_south", False)
    prefer_north = pref.get("prefer_north", False)
    prefer_near_home = pref.get("prefer_near_home", False)
    prefer_climate = pref.get("prefer_climate", False)

    components: List[Tuple[float, float, str]] = []  # (weight, score_0_100, reason_fragment)
    reasons: List[str] = []

    # 1) 距离/离家近 (权重 0.35)：有偏好时才计入，否则给中性 70
    dist_km = get_physical_distance(home_city, city) if home_city else 9999.0
    if prefer_near_home or pref.get("prefer_same_province"):
        if dist_km <= 0 or (home_city and city and home_city == city):
            dist_score = 100.0
            reasons.append("与家乡同城")
        elif dist_km < 200:
            dist_score = 95.0
            reasons.append(f"距家乡约{int(dist_km)}km，非常近")
        elif dist_km < 400:
            dist_score = 85.0
            reasons.append(f"距家乡约{int(dist_km)}km，较近")
        elif dist_km < 700:
            dist_score = 68.0
            reasons.append(f"距家乡约{int(dist_km)}km，适中")
        elif dist_km < 1100:
            dist_score = 45.0
            reasons.append(f"距家乡约{int(dist_km)}km，较远")
        else:
            dist_score = 22.0
            reasons.append(f"距家乡约{int(dist_km)}km，很远")
        components.append((0.35, dist_score, "距离"))
    else:
        components.append((0.35, 70.0, "距离(无偏好)"))

    # 2) 城市线级 (权重 0.35)：始终计入，用矩阵拉开差距
    tier = get_city_tier(city)
    tier_scores = TIER_SCORE_MATRIX.get(pref_tier, TIER_SCORE_MATRIX["一线"])
    tier_score = tier_scores.get(tier, tier_scores.get("三四线", 40))
    components.append((0.35, tier_score, "线级"))
    reasons.append(f"学校位于{tier}城市，您偏好{pref_tier}")

    # 3) 南北方 (权重 0.2)：有偏好时匹配 100/不匹配 25，无偏好 70
    south_north_score = 70.0
    if _GEO and hasattr(_GEO, "SOUTH_NORTH_MAP"):
        smap = _GEO.SOUTH_NORTH_MAP
        is_south = smap.get(city) if city in smap else smap.get(CITY_ALIASES.get(city, city))
        if is_south is not None:
            if prefer_south and prefer_north:
                south_north_score = 100.0
            elif prefer_south and is_south:
                south_north_score = 100.0
                reasons.append("符合南方城市偏好")
            elif prefer_north and not is_south:
                south_north_score = 100.0
                reasons.append("符合北方城市偏好")
            elif prefer_south or prefer_north:
                south_north_score = 25.0
                reasons.append("与南北方偏好不符")
    components.append((0.2, south_north_score, "南北方"))

    # 4) 气候 (权重 0.1)：有偏好时按 AQI 归一化，无偏好 70
    if prefer_climate and _GEO and hasattr(_GEO, "CITY_CLIMATE_MAP"):
        aqi = _GEO.CITY_CLIMATE_MAP.get(city, 90)
        climate_score = max(0.0, min(100.0, (120.0 - float(aqi)) / 80.0 * 100.0))
        components.append((0.1, climate_score, "气候"))
        reasons.append(f"空气质量AQI约{aqi}")
    else:
        components.append((0.1, 70.0, "气候(无偏好)"))

    total_weight = sum(w for w, _, _ in components)
    weighted_sum = sum(w * s for w, s, _ in components)
    final_score = weighted_sum / total_weight if total_weight > 0 else 50.0
    final_score = max(0.0, min(100.0, round(final_score, 2)))
    # 一线城市（北京、上海、广州、深圳）保底分，避免因距离等拉得过低
    if tier == "一线" and final_score < 58:
        final_score = max(final_score, 58.0)
        if not any("一线" in r for r in reasons):
            reasons.append("学校位于一线城市")
    reason_str = "；".join(reasons) if reasons else f"位于{tier}城市"
    return final_score, reason_str


def calculate_geo_score(
    school_major: SchoolMajor,
    user_input: UserInput,
    context: Dict[str, Any] = None,
) -> float:
    """
    地理位置评分统一入口。输出 0–100。
    - 若 context 提供 llm_config 且 use_llm_location_score 为 True，优先用大模型综合打分（缓存复用）。
    - 否则用规则四维（距离、线级、南北方、气候）加权打分，区分度更高。
    """
    context = context or {}
    city = getattr(school_major, "city", None) or ""
    city = _resolve_city(city) or city or ""
    # 若 SchoolMajor 上没有城市信息，尝试从就业数据模块推断一次
    if not city:
        try:
            from data_access.employment_gaokao import get_school_employment_components
            school_name = getattr(school_major, "school_name", "") or ""
            if school_name:
                _, _, _, emp_city = get_school_employment_components(school_name, context)
                city = _resolve_city(emp_city) or emp_city or ""
                if city:
                    logger.debug("地理评分：通过就业数据补全城市 %s -> %s", school_name, city)
        except Exception as e:
            logger.debug("地理评分：尝试从就业数据补全城市失败 %s: %s", getattr(school_major, "school_name", ""), e)
    # 所属地为一线的院校：若 city 为空或未识别为一线，则按校名推断（如北京航空航天大学 -> 北京）
    school_name = getattr(school_major, "school_name", "") or ""
    if school_name:
        for tier1_city in ("北京", "上海", "广州", "深圳"):
            if school_name.strip().startswith(tier1_city):
                if not city or get_city_tier(city) != "一线":
                    city = tier1_city
                    logger.debug("地理评分：按校名推断一线城市 %s -> %s", school_name, city)
                break
        # 特例：如中国人民大学等不以城市名开头但实际位于北京的院校，显式映射到北京
        if "中国人民大学" in school_name and (not city or get_city_tier(city) != "一线"):
            city = "北京"
            logger.debug("地理评分：中国人民大学按校名推断城市 -> 北京")
    if not city:
        if context is not None:
            context["_last_location_score_reason"] = "学校城市信息缺失"
        return 50.0

    pref = _build_user_location_preference(user_input)

    # 可选：LLM 路径（缓存 key 含偏好摘要与城市，避免重复调用）
    use_llm = context.get("use_llm_location_score", True) and context.get("llm_config")
    if use_llm:
        try:
            from data_access.llm_service import LLMService
            summary = _user_pref_summary_for_llm(pref)
            llm_service = LLMService(context["llm_config"])
            out = llm_service.score_location_match(summary, city, context)
            score_val = float(max(0.0, min(100.0, out.get("score", 50.0))))
            # 一线城市（北京、上海、广州、深圳）保底分，避免被评得过低
            tier = get_city_tier(city)
            if tier == "一线" and score_val < 58:
                score_val = 58.0
            reason = out.get("reason") or "地理位置综合匹配"
            if context is not None:
                context["_last_location_score_reason"] = reason
            return score_val
        except Exception as e:
            logger.debug("地理位置 LLM 评分失败，回退规则: %s", e)

    # 规则打分（即使 _GEO 未加载也执行，使用兜底函数）
    try:
        score_val, reason_str = _rule_based_location_score(city, pref)
        if context is not None:
            context["_last_location_score_reason"] = reason_str
        score_val = float(score_val)
        # 一线城市保底分（规则路径已在 _rule_based_location_score 内处理，此处防漏）
        tier = get_city_tier(city)
        if tier == "一线" and score_val < 58:
            score_val = 58.0
        return score_val
    except Exception as e:
        logger.warning("地理规则评分异常 city=%s: %s", city, e, exc_info=True)
        if context is not None:
            context["_last_location_score_reason"] = f"评分异常: {str(e)}"
        return 50.0
