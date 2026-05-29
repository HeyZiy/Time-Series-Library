#!/usr/bin/env bash
# 一键跑 BC 数据集所有 baseline + 学习模型，跑完汇总指标对比。
# 用法： bash scripts/BC/run_all.sh

set -e
cd "$(dirname "$0")/../.."  # 跳到仓库根

SCRIPTS=(
  "scripts/BC/naive.sh"        # last / mean / yesterday / lastweek / HA-2w
  "scripts/BC/DLinear.sh"
  "scripts/BC/PatchTST.sh"
  "scripts/BC/iTransformer.sh"
  "scripts/BC/TimesNet.sh"
  "scripts/BC/TimeXer.sh"
)

for s in "${SCRIPTS[@]}"; do
  echo "================================"
  echo ">>> running $s"
  echo "================================"
  bash "$s"
done

echo
echo "================================"
echo "Summary (results/<setting>/metrics.csv):"
echo "================================"
python - <<'PY'
import os, csv
root = "./results"
rows = []
for setting in sorted(os.listdir(root)):
    f = os.path.join(root, setting, "metrics.csv")
    if not os.path.isfile(f):
        continue
    with open(f) as fp:
        r = list(csv.DictReader(fp))
    if not r:
        continue
    m = r[0]
    rows.append((setting, m))

if not rows:
    print("(no metrics.csv found)")
else:
    keys = ["mae", "mse", "rmse", "mape", "wmape", "r2"]
    header = ["setting"] + keys
    widths = [max(len(h), 12) for h in header]
    widths[0] = max(widths[0], max(len(s) for s, _ in rows))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    print(fmt.format(*("-" * w for w in widths)))
    for s, m in rows:
        vals = [s] + [f"{float(m[k]):.4f}" if k in m else "-" for k in keys]
        print(fmt.format(*vals))
PY
