"""方面级分析：把评论按卫生/服务/隔音/位置/早餐/性价比等维度拆解。

方法：关键词词典定位方面，情感词判断该方面是夸是骂。
这是可解释的基线方法；后续可升级为方面级情感分类模型（ABSA）。
"""

ASPECT_KEYWORDS = {
    "卫生": ["干净", "卫生", "整洁", "灰尘", "脏", "保洁", "床品"],
    "服务": ["服务", "前台", "工作人员", "态度", "热情", "冷淡"],
    "隔音": ["隔音", "安静", "吵", "声音", "走廊"],
    "位置": ["位置", "地铁", "出行", "打车", "楼下", "地段", "停车"],
    "早餐": ["早餐", "早饭", "餐厅"],
    "性价比": ["价格", "性价比", "划算", "便宜", "贵", "值回"],
    "设施": ["空调", "热水", "电梯", "健身房", "办公桌", "卫生间", "床"],
}

POSITIVE_WORDS = ["好", "干净", "整洁", "舒服", "方便", "丰富", "丰盛", "热情",
                  "专业", "划算", "便宜", "安静", "不错", "绝佳", "足", "快", "大"]
NEGATIVE_WORDS = ["差", "脏", "贵", "吵", "慢", "小", "旧", "冷淡", "一般",
                  "排队", "久", "硬", "不稳定", "不好吃", "灰尘"]


def analyze_aspects(reviews):
    """输入评论列表，输出每个方面的提及次数、正负计数和代表评论。"""
    result = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        pos, neg, examples = 0, 0, []
        for text in reviews:
            if not any(k in text for k in keywords):
                continue
            p = sum(w in text for w in POSITIVE_WORDS)
            n = sum(w in text for w in NEGATIVE_WORDS)
            if p > n:
                pos += 1
            elif n > p:
                neg += 1
            else:
                continue
            if len(examples) < 2:
                examples.append(text)
        total = pos + neg
        if total:
            result[aspect] = {
                "提及次数": total,
                "正面": pos,
                "负面": neg,
                "好评率": round(pos / total, 3),
                "代表评论": examples,
            }
    return result


def summarize(aspect_result):
    """根据方面结果生成优缺点总结。"""
    pros, cons = [], []
    for aspect, s in sorted(aspect_result.items(),
                            key=lambda x: x[1]["提及次数"], reverse=True):
        if s["好评率"] >= 0.7 and s["正面"] >= 2:
            pros.append(f"{aspect}（好评率 {s['好评率']:.0%}，{s['提及次数']} 条提及）")
        elif s["好评率"] <= 0.4 and s["负面"] >= 2:
            cons.append(f"{aspect}（好评率 {s['好评率']:.0%}，{s['提及次数']} 条提及）")
    return {"优点": pros, "缺点": cons}
