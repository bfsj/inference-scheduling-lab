"""Online, batch-wide choice in V1. No request type, arrival trace or length oracle."""
from collections import deque
# Rounded from former GPU 0 diagnostic (ms/step, dynamic piecewise V1).
# k=1 from mix8, k=2 from mix4, k=4 from single QA; not a portable latency law.
COST={1:12.90,2:17.82,4:29.09}

class History:
    def __init__(self):
        self.rows=deque(maxlen=16)
    def add(self,k,accepted):
        if not 0<=accepted<=k<=4:raise ValueError((k,accepted))
        if k:self.rows.append((k,accepted))
    def gains(self):
        # P(accept i | earlier accepted). Missing deeper evidence falls
        # back to a smoothed success rate of the first proposal.
        reached=[0]*4
        ok=[0]*4
        for k,a in self.rows:
            for j in range(min(k,a+1)):
                reached[j]+=1
                ok[j]+=int(a>j)
        p=(ok[0]+1.4)/(reached[0]+2)
        prob=1.
        benefit=1.
        result={}
        for j in range(4):
            prob*=p if j==0 else (ok[j]+2*p)/(reached[j]+2)
            benefit+=prob
            if j+1 in COST:result[j+1]=benefit
        return result

def choose(states,last=1,pressure=False):
    if pressure:return 1,'prefill',{}
    if not states or all(not x.rows for x in states):return 2,'probe',{}
    gains=[h.gains() for h in states]
    rates={k:sum(g[k] for g in gains)/len(gains)/ms for k,ms in COST.items()}
    best=max(rates,key=rates.get)
    if last in COST and rates[best]<1.02*rates[last]:
        return last,'hold',rates
    return best,'rate',rates
