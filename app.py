"""酒店评论智能分析系统

流程：选择酒店与房型 -> 逐条情感分析（BERT/ONNX，可选）-> 方面拆解 -> 优缺点总结。
无模型文件时自动降级为词典情感判断，保证克隆下来即可运行演示。
启动：python3 app.py，然后打开 http://127.0.0.1:8000/
"""
import json, math, os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
from src.aspects import analyze_aspects, summarize, POSITIVE_WORDS, NEGATIVE_WORDS

DATA = json.load(open("data/demo_reviews.json", encoding="utf-8"))

# --- 可选：加载 ONNX 情感模型（部署时把 deploy_model/ 放在项目根目录） ---
_sess = _tok = None
if os.path.exists("deploy_model/model.onnx"):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    _tok = Tokenizer.from_file("deploy_model/tokenizer.json")
    _sess = ort.InferenceSession("deploy_model/model.onnx",
                                 providers=["CPUExecutionProvider"])

def sentiment(text):
    """返回 (label, 好评概率)。有 BERT 模型用模型，否则词典降级。"""
    if _sess is not None:
        import numpy as np
        ids = ([101] + _tok.encode(text).ids + [102])[:128]
        pad = 128 - len(ids)
        feed = {"input_ids": np.array([ids + [0] * pad], dtype=np.int64),
                "attention_mask": np.array([[1] * len(ids) + [0] * pad], dtype=np.int64),
                "token_type_ids": np.zeros((1, 128), dtype=np.int64)}
        logits = _sess.run(None, feed)[0][0]
        p = [math.exp(x) for x in logits]
        prob = p[1] / sum(p)
    else:
        pos = sum(w in text for w in POSITIVE_WORDS)
        neg = sum(w in text for w in NEGATIVE_WORDS)
        prob = (pos + 0.5) / (pos + neg + 1)
    return ("好评" if prob >= 0.5 else "差评"), round(prob, 4)

def analyze_room(hotel_id, room_id):
    for hotel in DATA["hotels"]:
        if hotel["id"] != hotel_id:
            continue
        for room in hotel["room_types"]:
            if room["id"] != room_id:
                continue
            reviews = room["reviews"]
            scored = [{"评论": t, "情感": sentiment(t)[0],
                       "好评概率": sentiment(t)[1]} for t in reviews]
            pos = sum(s["情感"] == "好评" for s in scored)
            aspects = analyze_aspects(reviews)
            return {"酒店": hotel["name"], "房型": room["name"],
                    "评论总数": len(reviews), "好评数": pos,
                    "整体好评率": round(pos / len(reviews), 3),
                    "方面分析": aspects, "总结": summarize(aspects),
                    "评论明细": scored}
    return {"error": "未找到该酒店或房型"}

HTML = open("src/index.html", encoding="utf-8").read() \
    if os.path.exists("src/index.html") else "<h1>Hotel Review Analysis</h1>"

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/hotels":
            body = json.dumps(DATA, ensure_ascii=False).encode()
            ctype = "application/json; charset=utf-8"
        elif u.path == "/api/analyze":
            body = json.dumps(analyze_room(q.get("hotel", [""])[0],
                                           q.get("room", [""])[0]),
                              ensure_ascii=False).encode()
            ctype = "application/json; charset=utf-8"
        elif "text" in q:
            label, prob = sentiment(q["text"][0])
            body = json.dumps({"label": label, "好评概率": prob,
                               "差评概率": round(1 - prob, 4)},
                              ensure_ascii=False).encode()
            ctype = "application/json; charset=utf-8"
        else:
            body, ctype = HTML.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    print("已启动，端口 8000，模型:", "BERT/ONNX" if _sess else "词典降级")
    HTTPServer(("0.0.0.0", 8000), H).serve_forever()
