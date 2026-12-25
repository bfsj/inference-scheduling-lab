"""Tables are generated exclusively from the replay ledger and the frozen scoring rule."""
from capacity_rules import MODES

def make(s,t,spread):
    w=[]
    def line(v=''): w.append(v)
    def table(header):
        line('|'+header+'|')
        line('|'+('|'.join('---' for _ in header.split('|')))+'|')
    def row(*args):
        line('|'+'|'.join(map(str,args))+'|')
    rates=s['rates']
    meta=s['meta']
    monitor=s['ownership']
    cells=t['cells']
    def series(rate,mode,group='cells'):
        return [x for x in t[group] if x['rate']==rate and x['mode']==mode]
    def status(v):
        return {'fail':'未达标','pass':'达标','unknown':'无效轮不足以判定','open':'未测到失败'}[v]
    def ceiling(c):
        return '—' if c is None else str(c)
    line('# 双卡张量并行（TP=2）服务容量测试报告')
    line()
    line(f"Qwen3-4B，BF16，vLLM {meta['versions']['vllm']}，两张 RTX 4090 做 TP=2。"
         f"同一服务完成 {len(cells)} 组，共 {len(t['requests']):,} 次计分请求，每组 64 条。"
         "按开放式轨迹到达，其中 16 条生成 128 token，另 48 条生成 8 token。每个输入率测四轮，策略顺序轮换。")
    line()
    line("每条请求从实际发出到首个非空 SSE 事件不超过 250 ms，且任意相邻非空事件间隔不超过 100 ms 才算按时。"
         "每轮至少 61/64 且四轮全过才算该档达标。从低到高连续通过才计入上界前的通过档。"
         "这里衡量的是短轨迹的实测输入率，不能当作长时间运行的容量承诺。")
    line()
    table("策略|连续达标最高输入率|紧随测试档|下一档判定|改从计划到达计首字的最高连续达标档")
    for mode in MODES:
        a=s['arms'][mode];f=a['capacity']
        row(mode,ceiling(f['highest']),ceiling(f['next']),status(f['status']),ceiling(a['planned_capacity']['highest']))
    line()
    line("单位为请求/秒。破折号表示没有符合该列条件的实测档。"
         +("预定的 8/12 档过渡条件成立，七档完成后在同一服务追加 10 请求/秒的全部四组和四轮。该档晚于其他档。"
           if s['extra']['extend'] else "预定的 8/12 档过渡条件未成立，无补档。"))
    line()
    line("## 各轮达标请求数")
    line()
    line("每格按第 1 至 4 轮顺序列出达标数，分母均为 64。若发包迟到 P95 超过 10 ms 或最大超过 50 ms，该轮同档全组不判分，表内显示 ×。")
    line()
    table("输入率|"+"|".join(MODES))
    for rate in rates:
        row(rate,*[' / '.join(str(v) if v is not None else '×' for v in s['arms'][m]['levels'][rate]['counts']) for m in MODES])
    line()
    line("## 低到达率下的逐轮对比")
    line()
    line("停顿差为 mixed512 减 native 的长流最大间隔 P95。首事件差为 stepfit 减 mixed512 的全部 64 条首事件 P95。"
         "两种延迟差都以负值为改善。逐条差另按工单 ID 对齐再取中位数，和两个 P95 相减不同。"
         "后两列比较 stepfit 与 mixed512 的达标变化。")
    line()
    table("输入率|轮|停顿差 ms|首事件差 ms|同 ID 首事件差中位 ms|达标数 固定→按需|新增 / 失去达标")
    for r in t['low_rates']:
        if r['rate']>12 or not r['valid']:continue
        row(r['rate'],r['round'],f"{r['fixed_minus_native_gap']:+.2f}",f"{r['stepfit_minus_fixed_ttft']:+.2f}",
            f"{r['same_id_median_delta']:+.2f}",f"{r['fixed_pass']}→{r['stepfit_pass']}",
            f"{r['newly_on_time']} / {r['no_longer_on_time']}")
    line()
    for rate in rates:
        if rate>12:continue
        v=[r for r in t['low_rates'] if r['rate']==rate and r['valid']]
        if v:
            line(f"- {rate} 请求/秒，固定 512 相对原生缩短长流停顿 {sum(r['fixed_reduced_gap'] for r in v)}/{len(v)} 轮。"
                 f"按需收尾相对固定 512 同时做到达标数不降、首事件 P95 下降 {sum(r['nonloss_faster'] for r in v)}/{len(v)} 轮。")
    line()
    line("[逐轮数据](low_rates.csv)还给出全部输入率下的同 ID 首字更快数。四轮同向只说明这一组采样方向一致。")
    line()
    line("## 首事件、流间隔与达标吞吐")
    line()
    line("报告有效轮中位数 [最低，最高]。首事件取全部 64 条请求的 P95。每条长回答先取最大间隔，再跨 16 条取最近秩 P95，即最慢的一条。"
         "达标吞吐等于按时完成数除以首条发出至末条结束的秒数，计入排空。失败分类按所有有效轮合计。")
    line()
    table("输入率|策略|首事件 P95 ms|长流最大间隔 P95 ms|达标请求/秒|只超首字 / 只超间隔 / 都超")
    for rate in rates:
        for m in MODES:
            v=series(rate,m)
            bad=[sum(x[k] for x in v if x['valid']) for k in ('first_only','gap_only','both')]
            row(rate,m,spread(v,'ttft_p95_ms'),spread(v,'long_max_gap_p95_ms'),spread(v,'goodput_rps',3),' / '.join(map(str,bad)))
    line()
    line("## 调度策略同轮配对与输出")
    line()
    line("以下为 stepfit 减去对应对照，每轮先作差，再取中位数及范围。延迟差为负表示更快，达标吞吐差为正表示更高。"
         "最后两列是相同工单 ID 首个 token、一整条输出完全相同的数量。另列 stepfit 自身第 1/2 轮及第 3/4 轮的重复对照。"
         "生成轨迹存在差异时，时间包含随输出变化的影响。这里的计数不能定位分叉原因。")
    line()
    table("输入率|对照|首事件 P95 差 ms|长流停顿差 ms|达标吞吐差 请求/秒|首个相同|整条相同")
    for rate in rates:
        for m in MODES:
            p=[r for r in t['self' if m=='stepfit' else 'pairs'] if
               r['rate']==rate and r['base']==m and r['other']=='stepfit' and r['valid']]
            score=lambda k:f"{sum(r[k] for r in p)}/{len(p)*64}" if p else '—'
            row(rate,m if m!='stepfit' else "自身复测",spread(p,'ttft_p95_ms'),spread(p,'long_max_gap_p95_ms'),
                spread(p,'goodput_rps',3),score('same_first'),score('same'))
    line()
    line("## 自适应限长的触发次数与请求覆盖范围")
    line()
    line("native 与 adaptive 使用同一记录器。native 沿用原生默认预算。adaptive 在调用原生调度时启用自适应阈值，"
         "N 为运行与等待请求之和。当 N>1 时，单个请求的上限为 max(128, 2048 // N)。"
         "只有剩余输入超过阈值、分配恰等于阈值且本步总预算有余量，才算一次可确认的拆分。"
         "同一条请求可被拆分多次。mixed512 约束混合步总量，stepfit 仅在预计来得及且可一次收尾时扩大预算。")
    line()
    table("输入率|adaptive 确认拆分|其中阈值>128|受影响请求数|stepfit 尝试收尾|当步足额并输出")
    for rate in rates:
        def total(m,k):return sum(x[k] for x in series(rate,m) if x['valid'])
        row(rate,total('adaptive','confirmed_splits'),total('adaptive','above128'),total('adaptive','affected'),
            total('stepfit','finish'),total('stepfit','finish_exact'))
    line()
    demo=next((r for r in t['adaptive'] if r['confirmed_split'] and r['threshold']>128),None)
    if demo:
        r=demo
        line(f"例子取 {r['case']}，引擎步骤 {r['step']}，请求 {r['id']}。N={r['eligible']}，剩余 {r['remaining']} token，"
             f"动态阈值 {r['threshold']}，实际分到 {r['given']}。该步所有请求合计 {r['step_tokens']}/2048 token。")
        line()
    line("## 可信范围")
    line()
    line(f"监控共 {monitor['run_samples']} 次采样，最大间隙 {monitor['max_spacing_s']:.3f} 秒。"
         f"计分时段共 {monitor['scored_samples']} 次，每格至少 {monitor['min_per_cell']} 次，每卡可归属到固定的单个 worker。"
         f"全程出现 {monitor['group_only_gpu_samples']} 个仅能确认到进程组的卡采样、{monitor['draining_polls']} 次退出清理采样。"
         "专用实例跳过空闲预检，保留双卡锁及运行监控。宿主 PID 与容器进程用设备句柄及进程树映射。"
         "无法排除采样间隙内的活动或主机 CPU、总线和存储干扰。")
    line()
    line(f"全部格最大发包迟到 P95 为 {max(v['lag_p95_ms'] for v in cells):.2f} ms，"
         f"单次最大 {max(v['lag_max_ms'] for v in cells):.2f} ms，失效配对数 {len(s['late'])}。"
         f"合并事件总计 {sum(v['merged_events'] for v in cells)} 个。"
         "统计单位为非空 SSE 事件，不将被合并 token 的生成时刻从传输时间倒推。")
    line()
    line("[实验协议](../PROTOCOL.md) · [逐轮原始统计](cells.csv) · [同轮六组对照](pairs.csv) · [各策略自对照](self.csv) · [汇总与设备信息](summary.json)")
    return '\n'.join(w)+'\n'

