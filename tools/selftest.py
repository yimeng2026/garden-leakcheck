"""自测：注入的精确/近重复必须被检出；干净集必须通过。"""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr = os.path.join(HERE, "tools", "_train.csv")
te = os.path.join(HERE, "tools", "_test.csv")

clean = "the quick brown fox jumps over the lazy dog near the river bank today"
with open(tr, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "text"])
    w.writerow(["t1", clean])
    w.writerow(["t2", "an unrelated record about quantum sensing calibration"])
with open(te, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "text"])
    w.writerow(["s1", clean])                                        # 精确重复
    w.writerow(["s2", clean.replace("river", "canal")])              # 近重复（换单词）
    w.writerow(["s3", "totally different content about aerogel packaging safety"])

r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "leakcheck.py"),
                    "--train", tr, "--test", te, "--id-col", "id"],
                   capture_output=True, text=True, timeout=300)
out = json.loads(r.stdout)
assert out["exact_duplicates"] == 1, out
assert out["near_duplicates"] >= 1, out
assert out["verdict"] == "未通过", out
print("selftest OK:", json.dumps({"exact": out["exact_duplicates"],
                                  "near": out["near_duplicates"]}))
