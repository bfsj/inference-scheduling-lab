"""Human-readable numerical appendix, derived without GPU packages."""
from statistics import median

ARMS=('base','k1','k2','dyn','adapt','guard','gate','split','both','block','konly')
NAMES=('原生普通','原生 K1','原生 K2','原生查表','旧 P1','旧 P4','仅容量开关','修正限 K','联合','仅分块','仅限 K')
N=dict(zip(ARMS,NAMES))
LONG=['conversation','toolagent']
SHORT=['copy1','code1','qa1','newcode','newqa','mix4','fresh4','mix8','mix12','tail12','insert4','newlong']

def build(dest,windows,effects):
    out=['# 逐项数据','',
        '[逐轮数据](windows.csv) · [逐请求数据](requests.csv)',
        '', '每项取逐轮中位数。成对变化先在同一轮计算，再取中位数。括号给出最小和最大值，均保留迟发。空格用横线表示未测或不适用。','']
    def table(header):
        out.extend(['| '+' | '.join(header)+' |','|:--|'+'--:|'*(len(header)-1)])
    def row(*args):
        out.append('| '+' | '.join(map(str,args))+' |')
    def cell(s,a,k='tps',scale=1):
        vals=[w[k]/scale for w in windows if w['arm']==a and w['scene']==s and w[k] is not None]
        return f'{median(vals):.2f}' if vals else '—'
    def delta(s,a,ref,k):
        r=next((r for r in effects if r['scene']==s and r['arm']==a and r['reference']==ref),None)
        if not r or r[k] is None:return '—'
        return f"{r[k]:+.2f} ({r[k+'_lo']:+.2f}, {r[k+'_hi']:+.2f})"
    out+=['## 短请求四轮','',
          '按全部请求计算输出吞吐，单位为 token/s。K 表示下一步草稿宽度，原生查表按批大小选择宽度。','']
    table(['负载']+list(NAMES))
    for s in SHORT:row(s,*(cell(s,a) for a in ARMS))
    out+=['','### 长输入插入','',
        '老流停顿取原四人各自最长非空 SSE 事件间隔中的最大值。新请求取计划到达至第一个非空事件的 TTFT，下表单位均为 ms。','']
    table(['策略','insert4 老流停顿','insert4 新 TTFT','newlong 老流停顿','newlong 新 TTFT'])
    for a in ARMS:row(N[a],*(cell(s,a,k) for s in SHORT[-2:] for k in ['gap_p95','extra_ttft']))
    out+=['','变化以行前者减后者计算。负值表示用时减少。','']
    table(['负载','对照','老流停顿变化 ms','新人 TTFT 变化 ms'])
    for s in SHORT[-2:]:
        for a,ref in [('both','base'),('both','adapt'),('both','guard'),('split','guard'),('block','adapt'),('konly','adapt')]:
            row(s,N[a]+' − '+N[ref],delta(s,a,ref,'d_gap_p95'),delta(s,a,ref,'d_extra_ttft'))
    for s in LONG:
        out+=['',f'## Mooncake {s} 两轮','',
              'TTFT 是计划到首字，TPOT 是每请求首末非空事件之差除以输出 token 数减一。停顿为每请求最长非空事件间隔。三项均取跨请求 P95，再取两轮中位数。','']
        table(['策略','token/s','TTFT (s)','TPOT (ms)','停顿 (ms)','停顿超 1 s 人数','达标人数'])
        for a in ARMS:
            if a in ('k1','dyn'):continue
            row(N[a],cell(s,a),cell(s,a,'ttft_p95',1000),cell(s,a,'tpot_p95'),cell(s,a,'gap_p95'),cell(s,a,'over1s'),cell(s,a,'passed'))
        out+=['','逐轮值。人数按整条请求统计，首字不超过 250 ms 且任意后续间隔不超过 100 ms 才达标。','']
        table(['轮次','策略','token/s','TTFT P95 (s)','TPOT P95 (ms)','停顿 P95 (ms)','停顿超 1 s 人数','达标/总数'])
        def order(w):return (w['rep'],ARMS.index(w['arm']))
        cut=sorted([w for w in windows if w['scene']==s],key=order)
        for w in cut:
            row(w['rep'],N[w['arm']],f"{w['tps']:.2f}",f"{w['ttft_p95']/1000:.2f}",
                f"{w['tpot_p95']:.2f}",f"{w['gap_p95']:.2f}",w['over1s'],f"{w['passed']}/{w['n']}")
        out+=['','速度变化按同轮 token/s 比值减一计算，其余为耗时之差。','']
        table(['对照','吞吐变化 %','TTFT P95 变化 ms','停顿 P95 变化 ms'])
        for a,ref in [('gate','adapt'),('gate','k2'),('gate','base'),('both','guard'),('both','gate'),('both','base'),('split','guard'),('block','adapt'),('konly','adapt')]:
            row(N[a]+' − '+N[ref],*(delta(s,a,ref,k) for k in ('delta_pct','d_ttft_p95','d_gap_p95')))
        out+=['','调度动作按出现次数统计。重复输入为累计调度的输入 token 减原输入量。同一请求可能多次被抢占。原生服务未加同样的调度插桩。','']
        table(['轮次','策略','跳过草稿步/总步','无输入仍强制限 K','抢占','重复输入 token','起草 token','接受 token'])
        for w in cut:
            if w['steps'] is None:continue
            row(w['rep'],N[w['arm']],f"{w['skipped']}/{w['steps']}",*(w[k] for k in ['empty_limit','preempted','extra_pre','draft','accept']))
    late=[f"{w['scene']} {w['rep']} {N[w['arm']]}（最大迟发 {w['lag_max']:.2f} ms）" for w in windows if not w['timely']]
    out+=['','## 核验','', '迟发窗口为'+('、'.join(late) or '零')+'。','',
         '[监控摘要](monitor.csv) · [调度细分](mechanism.csv)','']
    (dest/'tables.md').write_text('\n'.join(out),encoding='utf8',newline='\n')
