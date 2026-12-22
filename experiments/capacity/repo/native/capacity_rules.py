"""Predeclared order, optional transition, and conservative grid capacity."""
import json
from report import summarize
from workloads import prepare

MODES=("native","adaptive","mixed512","stepfit")
RATES=(8,12,16,20,24,32,48)
# Williams square. Each position once, each ordered predecessor pair once.
ORDER=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
def applicable(plan):
    return (tuple(plan["arms"])==MODES and tuple(plan["rates"])==RATES and
            plan["rounds"]==4 and plan["offset"]==0 and plan["inputs"]=="holdout")

def rotate(arms,rates,rounds,offset):
    for i in range(offset,offset+rounds):
        for rate in rates:
            for pos in ORDER[i%4]:
                mode=arms[pos]
                yield dict(case=f"r{i+1}-{rate:g}-{mode}",round=i+1,rate=rate,mode=mode)

def grade(values):
    if len(values)!=4 or any(v is None for v in values):
        return "unknown"
    return "pass" if min(values)>=61 else "fail"

def frontier(grades):
    highest=None
    for rate,status in sorted(grades.items()):
        if status!="pass":
            return dict(highest=highest,next=rate,status=status)
        highest=rate
    return dict(highest=highest,next=None,status="open")

def extension(cells):
    return any(grade(v["8"])=="pass" and grade(v["12"])=="fail" for v in cells.values())

def bridge(root,runs):
    hold=prepare("holdout")["requests"]
    cells={mode:{"8":[],"12":[]} for mode in MODES}
    for i in range(1,5):
        for rate in (8,12):
            group={}
            for c in runs:
                if c["round"]==i and c["rate"]==rate:
                    rows=json.loads((root/(c["case"]+".json")).read_bytes())
                    group[c["mode"]]=summarize(rows,hold,sse=True)
            valid=all(x["valid_arrival"] for x in group.values())
            for mode in MODES:
                cells[mode][str(rate)].append(group[mode]["passed"] if valid else None)
    return dict(extend=extension(cells),control=cells)

