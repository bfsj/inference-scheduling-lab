import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import workloads

from budget import Budget, CALIBRATION, GRID, fit, interpolate
from collectives import TOKENS, cases, summarize as summarize_collectives
from explain_steps import explain
from nccl_report import audit_collectives, paths, check_trace_ranks
from route_probe import parse_torch_trace
from runtime import save
from slo_bench import sequence
from slo_report import audit, audit_window, data, diff_outputs, metrics, smoke_check


class TestBudget(unittest.TestCase):
    def setUp(self):
        self.times = {1:8,16:10,64:15,128:23,256:32,512:50,960:80}
        self.rows = [dict(case="profile",kind="step",work={"a":n},tokens=n,
                          pending=0,total_ms=self.times[n]) for n in CALIBRATION for _ in range(4)]
        self.comm = dict(all_reduce={str(n):dict(event_us=dict(rounds=[20,20,20,20,20,62,62,62]))
                                    for n in (1,128,1024)})
        self.profile = fit(self.rows,4,self.comm)
        self.delay = Budget(self.profile,"delay")
        self.aware = Budget(self.profile,"comm")

    def test_fixed_mixed_does_not_change_unmixed_steps(self):
        fixed = Budget(self.profile,"mixed512")
        dynamic = Budget(self.profile,"balanced")
        for active,wait in ((0,None),(0,0),(0,205),(9,None)):
            args = 2048,active,0,wait,0
            self.assertEqual(fixed.choose(*args),dynamic.choose(*args))
        self.assertEqual(fixed.choose(2048,0,0,0,0).cap,960)
        self.assertEqual(fixed.choose(2048,9,0,None,0).cap,9)

    def test_fixed_mixed_includes_decode_and_respects_ceiling(self):
        fixed = Budget(self.profile,"mixed512")
        for age in (0,125,201):
            for covered in (False,True):
                choice = fixed.choose(2048,9,100,age,20,covered)
                self.assertEqual(choice.cap-9,503)
                self.assertEqual(choice.ar_margin_ms,0)
                self.assertEqual(fixed.choose(256,9,100,age,20,covered).cap,256)
                self.assertEqual(fixed.choose(1024,520,0,age,0,covered).cap,520+choice.floor)
        self.assertNotEqual(Budget(self.profile,"balanced").choose(2048,9,0,0,0).cap,512)

    def test_finish_exactly_one_prefill_within_old_fit(self):
        p = dict(envelope_ms={n:32+n*.02 for n in CALIBRATION},ar_tail_ms={})
        new = Budget(p,"stepaware")
        for remaining,cap in ((None,512),(1,512),(503,512),(504,513),(635,644),
                              (759,768),(760,512),(887,512)):
            result = new.choose(2048,9,0,0,0,remaining=remaining)
            self.assertEqual((result.fit_cap,result.cap),(768,cap))
            self.assertEqual(result.reason=="finish",cap>512)
            self.assertLessEqual(result.expected_ms,result.window_ms)
        self.assertEqual(new.choose(2048,9,0,0,0,remaining=887-352).cap,544)
        self.assertEqual(new.choose(2048,9,0,0,0,remaining=887-503).cap,512)
        with self.assertRaises(ValueError):
            new.choose(2048,9,0,0,0,remaining=0)

    def test_stepaware_preserves_urgency_and_no_mixed_path(self):
        algo = Budget(self.profile,"stepaware")
        old = Budget(self.profile,"balanced")
        for n in (0,1,9,16,521):
            for wait in (None,0,126,205):
                for gap in (0,60,98):
                    for covered in (False,True):
                        args = 2048,n,gap,wait,1,covered
                        expected = old.choose(*args)
                        got = algo.choose(*args,remaining=635)
                        self.assertEqual(got.fit_cap,expected.cap)
                        self.assertLessEqual(got.cap,expected.cap)
                        self.assertGreaterEqual(got.cap,n+expected.floor)
                        if not n or wait is None or expected.cap<=512:
                            self.assertEqual(got.cap,expected.cap)

    def test_check_exact_cost_inside_grid_gap(self):
        p = dict(envelope_ms={n:20+n*.025 for n in CALIBRATION},ar_tail_ms={})
        old,new=Budget(p,"stepaware"),Budget(p,"stepfit")
        args=(2048,9,0,0,0)
        self.assertEqual(old.choose(*args,remaining=551).cap,512)
        for n,expected in ((503,512),(504,513),(551,560),(635,644),(640,649),
                           (641,512),(887,512),(None,512)):
            r=new.choose(*args,remaining=n)
            self.assertEqual(r.fit_cap,512)
            self.assertEqual(r.cap,expected)
            self.assertLessEqual(r.expected_ms,r.window_ms)
        self.assertEqual(new.choose(555,9,0,0,0,remaining=551).cap,512)
        self.assertEqual(new.choose(2048,9,98,222,8,remaining=551).cap,73)
        self.assertEqual(new.choose(2048,9,98,222,8,True,remaining=551).cap,560)

    def test_profile_isolated_and_complete(self):
        self.assertEqual(interpolate({8:3,16:5},12),4)
        self.assertEqual(interpolate({8:3,16:5},32),5)
        with self.assertRaises(ValueError):
            fit(self.rows[:-1],4)
        self.rows[0]["pending"] = 1
        with self.assertRaises(ValueError):
            fit(self.rows,4)
        self.rows[0].update(pending=0,total_ms=float("nan"))
        with self.assertRaises(ValueError):
            fit(self.rows,4)

    def test_median_communication_not_added_again(self):
        self.assertAlmostEqual(self.aware.estimate(128)[0],23+42*72/1000)
        flat = dict(all_reduce={str(n):dict(event_us=dict(rounds=[100]*8)) for n in (1,1024)})
        model = Budget(fit(self.rows,4,flat),"comm")
        self.assertEqual(model.estimate(128),(23,0))
        with self.assertRaises(ValueError):
            Budget(fit(self.rows,4),"comm")
        with self.assertRaises(ValueError):
            fit(self.rows,4,dict(all_reduce={"128":self.comm["all_reduce"]["128"]}))

    def test_protection_under_deadline_and_aging(self):
        self.assertEqual(self.delay.choose(2048,1,1,1,0).cap,128)
        self.assertEqual(self.aware.choose(2048,1,1,1,0).cap,96)
        self.assertEqual(self.delay.choose(2048,5,78,110,20).cap,5)
        self.assertEqual(self.delay.choose(2048,5,78,125,20).cap,21)
        self.assertEqual(self.delay.choose(2048,5,78,200,20).cap,69)
        self.assertEqual(self.delay.choose(2048,5,10,None,1).cap,5)
        self.assertEqual(self.delay.choose(2048,0,0,0,0).cap,max(GRID))
        with self.assertRaises(ValueError):
            self.delay.choose(3,6,50,0,0)

    def test_cap_monotonicity_and_bounds(self):
        for model in (self.delay,self.aware):
            for limit in (16,80,128,1024,2048):
                for count in (1,8,16):
                    for wait in (0,125,250):
                        choices = [model.choose(limit,count,age,wait,1) for age in range(0,130)]
                        caps = [c.cap for c in choices]
                        self.assertTrue(all(count <= n <= limit for n in caps))
                        self.assertEqual(caps,sorted(caps,reverse=True))
                        self.assertTrue(all(c.expected_ms<=c.window_ms or
                                            c.reason in ("aged","protect") for c in choices))

    def test_high_decode_floor_and_pending_prediction(self):
        # A slow host can put even a 1-token decode over the old 25 ms threshold.
        profile = dict(envelope_ms={n:32+n*.02 for n in CALIBRATION},ar_tail_ms={})
        old, new = [Budget(profile,mode) for mode in ("delay","balanced")]
        self.assertEqual(old.choose(2048,4,4,20,0).reason,"protect")
        self.assertEqual(new.choose(2048,4,4,20,0).cap,768)
        self.assertEqual(new.choose(2048,4,55,20,12).cap,4)
        self.assertEqual(new.choose(2048,4,55,20,12,covered=True).cap,768)
        self.assertEqual(new.choose(2048,4,95,207,12).cap,68)
        self.assertEqual(new.choose(2048,4,95,None,12).cap,4)
        self.assertEqual(Budget(self.profile,"balanced_comm").choose(2048,1,0,0,0).cap,96)
        with self.assertRaises(ValueError):
            Budget(profile,"balanced_comm")

    def test_measured_load_not_smaller_than_decode(self):
        model = Budget(self.profile,"comm")
        for n in range(1,1025):
            ms, risk = model.estimate(n)
            self.assertGreaterEqual(ms,risk)
            self.assertLessEqual(risk,.5*(ms-risk)+1e-8)


class TestReplayAudit(unittest.TestCase):
    def test_long_input_control(self):
        a,b,c,d = [workloads.prepare(p) for p in workloads.PROFILES]
        self.assertEqual(workloads.digest(d),"6d3bbeef7800b224de304af4c7d4bc3716d24399847dce199722c919e4dd585a")
        self.assertEqual(tuple(len(d["requests"][i]["token_ids"]) for i in workloads.EXPANDED),
                         (551,635,887,551,635,551,887,551))
        self.assertEqual(c["warmup"],b["warmup"])
        self.assertEqual(workloads.digest(c),"2212b29b5db581951ec54cb99ae7971298b11c13cb80507d11ec0cd55eba3cf7")
        for x,y in zip(a["requests"],c["requests"]):
            if x["id"] in workloads.EXPANDED:
                self.assertEqual(len(y["token_ids"]),635)
                self.assertEqual(y["token_ids"][:346]+y["token_ids"][-9:],x["token_ids"])
                self.assertEqual(x["max_tokens"],y["max_tokens"])
            else:
                self.assertEqual(x,y)
        self.assertEqual(a["warmup"],b["warmup"])
        self.assertEqual(workloads.digest(a),"e463988be472ec8813c6f40c3676c0860cae667fef390366b22ca21c290538ae")
        self.assertEqual(workloads.digest(b),"2575bd5d2aa1cc6e7d5399d61a86c63119c5d1120ff6234be922a7617bf5cc45")
        for x,y in zip(a["requests"],b["requests"]):
            if x["id"] in workloads.EXPANDED:
                self.assertEqual(len(y["token_ids"]),887)
                self.assertEqual(y["token_ids"][:346]+y["token_ids"][-9:],x["token_ids"])
                self.assertEqual(x["max_tokens"],y["max_tokens"])
            else:
                self.assertEqual(x,y)

    def test_full_pipeline_with_alternative_workload(self):
        src = Path(__file__).parent/"evidence/20261220/probe03.json"
        r = json.loads(src.read_bytes())
        self.assertEqual(r["mode"],"mock_model_output")
        for kind in ("sync","async"):
            for mode in ("balanced","balanced_comm"):
                self.assertEqual(r[kind]["trace-"+mode]["mock_outputs"],2432)
        self.assertEqual(r["async"]["covered"],dict(busy=1,next=127))

    def test_real_model_smoke_separate_from_gpu(self):
        root = Path(__file__).parent/"evidence/20261220/cpu02"
        result = smoke_check(root)
        self.assertTrue(result["cpu"])
        for cell in result["checks"].values():
            self.assertEqual((cell["completed"],cell["output_tokens"]),(6,288))
        trial = result["checks"]["r1-48-delay"]
        self.assertEqual(trial["compared_to_native"]["same"],4)
        self.assertEqual(trial["reasons"]["aged"],13)
        self.assertEqual([r["work"] for r in result["checks"].values()],[1118,1118])
        stock = root.parent/"cpu03"
        self.assertEqual(smoke_check(stock)["stock"],"native")
        ref = data(stock,"r1-48-native.json")
        self.assertEqual(diff_outputs(ref,data(stock,"r2-48-native.json"))["same"],6)
        self.assertEqual(diff_outputs(ref,data(root,"r1-48-native.json"))["same"],6)
        self.assertEqual(diff_outputs(ref,data(root,"r1-48-delay.json"))["forks"],[
            dict(id=2,first_step=4,a=369,b=13), dict(id=5,first_step=57,a=264,b=894)])
        with self.assertRaises(ValueError):
            audit(root)

    def test_plugin_archive(self):
        path = Path(__file__).parent/"evidence/20261220/probe01.json"
        r = json.loads(path.read_bytes())
        self.assertEqual(r,json.loads(path.with_name("probe02.json").read_bytes()))
        self.assertEqual(r["mode"],"mock_model_output")
        for key in ("sync","async"):
            s = r[key]
            self.assertEqual(s["protected"],dict(live=1))
            self.assertEqual(s["aged"],dict(live=1,late=64))
            self.assertEqual(s["cached"],352)
            for mode in ("native","fixed128","fixed1024","adaptive","delay","comm"):
                self.assertEqual(s["trace-"+mode]["requests"],64)
                self.assertEqual(s["trace-"+mode]["mock_outputs"],2432)
        self.assertEqual(r["async"]["pipeline"]["live"],1)

    def test_distinct_callback_and_sse_clocks(self):
        key = "cmpl-r1-48-native-req-5-0-salt"
        steps = [dict(t=1+i*.03,seq=i,emitted=[key],work={key:1},cap=2048,tokens=1)
                 for i in range(3)]
        rows = [dict(id=5,start=.98,events=[[22,[1]],[155,[2,3]]])]
        stats = explain(rows,steps,"native",2048,None)
        self.assertEqual(stats["sse_stalls"],1)
        self.assertEqual(stats["callback_over_100_at_peak"],0)
        self.assertAlmostEqual(stats["worst"][0]["callback_ms"],60)
        self.assertTrue(stats["worst"][0]["merged"])

    def test_rank_local_profiler_classification(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"probe.json"
            save(path,dict(traceEvents=[dict(cat="kernel",ts=1,dur=3,name="ncclDevKernel_AllReduce_Sum"),
                dict(cat="kernel",ts=2,dur=1,name="custom_all_reduce"),
                dict(cat="cuda_runtime",ts=1,dur=2,name="ncclAllReduce")]))
            parsed = parse_torch_trace(path)
            self.assertEqual(parsed["counts"],dict(nccl_allreduce=1,other_allreduce=1))
            self.assertEqual(parsed["span_us"],3)
            self.assertEqual(parsed["sum_kernel_us"]["nccl_allreduce"],3)

    def test_profiles_must_be_distinct_tp_ranks(self):
        files = [Path(f"dp0_pp0_tp{i}_dcp0_ep{i}_rank{i}.121223.pt.trace.json.gz") for i in (1,0)]
        self.assertEqual(check_trace_ranks(files),[1,0])
        with self.assertRaises(ValueError):
            check_trace_ranks([files[0],Path("rank1.234.pt.trace.json.gz")])
        with self.assertRaises(ValueError):
            check_trace_ranks([files[0],Path("tp1_rank0.234.pt.trace.json.gz")])
            (path.parent/"nccl-3.log").write_text(
                "NCCL INFO NET/Socket : Using [0]lo\n"
                "NCCL INFO Channel 00/0 : 0[0] -> 1[1] via SHM/direct/direct\n")
            self.assertEqual(paths(path.parent),{"SHM/direct/direct":1})

    def test_order(self):
        arms = ["native","delay","adaptive"]
        runs = list(sequence(arms,[8,48],3,0))
        self.assertEqual([x["mode"] for x in runs[:3]],arms)
        self.assertEqual([x["mode"] for x in runs[6:9]],arms[::-1])
        self.assertEqual(runs[12:],list(sequence(arms,[8,48],1,2)))
        self.assertEqual(len({r["case"] for r in runs}),18)

    def test_misses_and_first_fork(self):
        reqs = [dict(id=i,max_tokens=n,token_ids=[10]) for i,n in enumerate([128,8,128,8])]
        def row(i,n):
            t,step = (251 if i%2 else 249),(101 if i>1 else 100)
            return dict(id=i,start=.25,end=20,input_tokens=1,usage=dict(completion_tokens=n),
                        e2e_ms=19000,lag_ms=2,events=[[t+j*step,[10+j]] for j in range(n)])
        rows = [row(q["id"],q["max_tokens"]) for q in reqs]
        stats = metrics(rows,reqs)
        self.assertEqual(stats["passed"],1)
        self.assertEqual(stats["scheduled_pass"],0)
        self.assertEqual(stats["failures"],dict(first=1,stall=1,both=1,**{"pass":1}))
        other = json.loads(json.dumps(rows))
        other[1]["events"][3][1][0] = 7
        self.assertEqual(diff_outputs(rows,other),
                         dict(same=3,pairs=4,forks=[dict(id=1,first_step=4,a=13,b=7)]))
        with self.assertRaises(ValueError):
            diff_outputs(rows,other[:-1])

    def test_gpu_gate_does_not_silently_ignore_foreign_pids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def sample(k,phase):
                card = dict(gpu=0,used=10,pid_bytes={},outside=[])
                if phase=="run":
                    card.update(pid_bytes={"10":1024},gpu=100)
                return dict(t=k,mono=k,phase=phase,cards={"0":card})
            rows = [dict(phase="config",uuids={"0":"demo"})]
            rows += [sample(i/2,"baseline") for i in range(31)]
            rows.append(dict(phase="launch",t=15.1,group=[0]))
            rows += [sample(i,"run") for i in (16,17,18,19)]
            rows.append(dict(phase="exit",rc=0,reason="",t=20))
            def write():
                (root/"monitor.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            write()
            self.assertEqual(audit_window(root)["baseline_s"],15)
            rows[-2]["cards"]["0"]["outside"] = [11]
            write()
            with self.assertRaises(ValueError):
                audit_window(root)
            self.assertTrue(audit_window(root,prefix=True,start=16,end=17.5)["prefix_only"])
            with self.assertRaises(ValueError):
                audit_window(root,prefix=True,start=16,end=18.5)
            rows[1]["cards"]["0"]["gpu"] = 1
            write()
            with self.assertRaises(ValueError):
                audit_window(root,prefix=True,start=16,end=17)

    def test_both_ranks_and_logical_shapes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"collectives.json",dict(visible="a,b",rounds=4,repeats=20))
            for rank in range(2):
                save(root/f"device-{rank}.json",dict(rank=rank,uuid="a,b"))
                with (root/f"rank-{rank}.jsonl").open("w") as f:
                    for i,op,n in cases(4):
                        print(json.dumps(dict(round=i,op=op,tokens=n,logical_bytes=n*5120,
                                              t=10,end=11,verified=True,rank=rank,repeats=20,
                                              event_us=10+rank+i,wall_us=15+rank)),file=f)
            self.assertEqual(summarize_collectives(root)["all_reduce"]["16"]["event_us"]["median"],12.5)
            with (root/"rank-1.jsonl").open("a") as f:
                print(json.dumps(dict(round=2,op="all_reduce",tokens=4)),file=f)
            with self.assertRaises(ValueError):
                summarize_collectives(root)

    def test_rank_devices_and_time_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"collectives.json",dict(visible="a,b",group="1,2",start=16,
                 rounds=8,repeats=40,warmup=8,tokens=TOKENS,width=2560,dtype="bfloat16"))
            for rank in range(2):
                save(root/f"device-{rank}.json",dict(rank=rank,uuid="a,b",pid=17+rank,nccl="test"))
                with (root/f"rank-{rank}.jsonl").open("w") as f:
                    for j,(idx,op,n) in enumerate(cases(8)):
                        print(json.dumps(dict(round=idx,op=op,tokens=n,logical_bytes=n*5120,
                              t=16+.01*j,end=16.005+.01*j,verified=True,rank=rank,repeats=40,
                              event_us=10+rank+idx,wall_us=15+rank)),file=f)
            def sample(phase,t):
                cards = {i:dict(gpu=0,used=1,pid_bytes={} if phase=="baseline" else {i+16:1024},
                                outside=[]) for i in (1,2)}
                return dict(phase=phase,mono=t,t=t,cards=cards)
            rows = [dict(phase="config",uuids={1:"a",2:"b"})]
            rows.extend(sample("baseline",j/2) for j in range(31))
            rows.append(dict(phase="launch",t=15.25,group=[1,2]))
            rows.extend(sample("run",j/2) for j in range(31,40))
            rows.append(dict(phase="exit",t=20,rc=0,reason=""))
            (root/"monitor.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            self.assertEqual(audit_collectives(root)["count_per_rank"],264)
            # A process visible on the other GPU is not ownership evidence for rank zero.
            save(root/"device-0.json",dict(rank=0,uuid="a,b",pid=18,nccl="test"))
            with self.assertRaises(ValueError):
                audit_collectives(root)
