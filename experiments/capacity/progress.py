"""Small HTTP-only interim read. Never label preliminary data final before the full monitor audit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'repo/native'))
from capacity_rules import MODES
from slo_report import metrics,data,diff_outputs
from workloads import prepare
root=Path("results")/sys.argv[1]
work=prepare("holdout")["requests"]
runs=data(root,"plan.json")["runs"]
pairs={}
for c in runs:
    file=c["case"]+".json"
    if not (root/file).is_file():break
    rows=data(root,file)
    pair=pairs.setdefault((int(c["rate"]),c["round"]),{})
    pair[c["mode"]]=(rows,metrics(rows,work))
print("HTTP only; provisional. Completed",sum(map(len,pairs.values())),"of",len(runs))
for (rate,rd),p in pairs.items():
    if set(p)!=set(MODES): continue
    print(rate,rd,"arrival OK",all(b["valid_arrival"] for a,b in p.values()),
          "; passed / TTFT / long gap / goodput / same as native")
    for m in MODES:
        a,b=p[m]
        print(m,b["passed"],*(round(b[k],3) for k in ("ttft_p95_ms","long_max_gap_p95_ms","goodput_rps")),
              diff_outputs(p["native"][0],a)["same"])

