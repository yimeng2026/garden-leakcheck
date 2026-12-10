# -*- coding: utf-8 -*-
"""数据泄露检查器（J3）。

检查两类最常见的「识别能力自欺」：
  1) 精确重复：train/test 中出现完全相同的记录哈希（record_sha256 列）；
  2) 近重复：归一化文本的 5-gram Jaccard 相似度 ≥ 阈值（默认 0.8）的跨集样本对。

用法：
  python tools/leakcheck.py --train train.csv --test test.csv --text-col text --id-col id
输出五态 JSON；发现泄露 ⇒ 主张判定=未通过（数据层面），模型精度本身作废。
"""
import argparse
import csv
import hashlib
import json
import re
import sys


def norm_text(s):
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def ngrams(s, n=5):
    s = norm_text(s)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i)


def load(path, text_col, id_col):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        rid = r.get(id_col) or hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:16]
        txt = r.get(text_col, "")
        h = hashlib.sha256(norm_text(txt).encode()).hexdigest()
        rows.append({"id": rid, "sha": h, "grams": ngrams(txt), "text": norm_text(txt)[:80]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--near-threshold", type=float, default=0.7,
                    help="判断参数：短文本上单词替换即可使 5-gram Jaccard 降到 ~0.75，"
                         "阈值必须在预注册写定并做敏感性说明")
    ap.add_argument("--max-report", type=int, default=10)
    a = ap.parse_args()
    tr, te = load(a.train, a.text_col, a.id_col), load(a.test, a.text_col, a.id_col)
    tr_hash = {r["sha"]: r for r in tr}
    exact = [t for t in te if t["sha"] in tr_hash]
    near = []
    tr_grams = {r["id"]: r["grams"] for r in tr}
    for t in te:
        if t["sha"] in tr_hash:
            continue
        for rid, g in tr_grams.items():
            j = jaccard(t["grams"], g)
            if j >= a.near_threshold:
                near.append({"train_id": rid, "test_id": t["id"], "jaccard": round(j, 3)})
                if len(near) >= a.max_report:
                    break
        if len(near) >= a.max_report:
            break
    verdict = "未通过" if (exact or near) else "通过"
    print(json.dumps({"verdict": verdict, "train_n": len(tr), "test_n": len(te),
                      "exact_duplicates": len(exact), "near_duplicates": len(near),
                      "samples": {"exact": [x["id"] for x in exact[:5]],
                                  "near": near[:5]}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
