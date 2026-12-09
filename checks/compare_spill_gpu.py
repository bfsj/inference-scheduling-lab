"""Compare serial ledgers with the concurrent workers, optionally replaying observed admissions."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from experiments.mooncake_trace import TraceRequest
from experiments.spill_trace_replay import Lane


def compare(study, dataset, path):
    item = json.loads(gzip.decompress(path.read_bytes()))
    arm = item["arm"]
    expected = json.loads((study/"offline/summary.json").read_bytes())[dataset+"-window"]["arms"][arm]
    with gzip.open(study/"offline"/f"{dataset}-window.csv.gz","rt",newline="") as stream:
        natural = {int(r["line"]):int(r["lane"]) for r in csv.DictReader(stream)
                   if r["arm"] == arm and r["status"] == "ok"}
    window = {r["line_id"]:TraceRequest.from_window(r) for r in
              (json.loads(line) for line in (study/"trace"/f"{dataset}-window.jsonl").read_bytes().splitlines())}
    if set(natural) != {r["id"] for r in item["rows"]}:
        raise ValueError(f"{path}: GPU replay differs from frozen runnable arrivals")
    if item["pages"] != 160 or item["stats"]["router"] != "work":
        raise ValueError(f"{path}: window and worker setup differ")
    aligned = [Lane(160,32,arm,32) for _ in range(2)]
    first_gpu = first_cpu = changed_lanes = 0
    worker_lanes = []
    for lane,cache in enumerate(aligned):
        rows = sorted((r for r in item["rows"] if r["lane"] == lane),
                      key=lambda r:r["admissions"][0]["lane_order"])
        worker_lanes.append(dict(lane=lane, requests=[r["id"] for r in rows],
                                 actual_prefill_tokens=sum(r["prefill_tokens"] for r in rows),
                                 output_tokens=sum(r["generated"] for r in rows),
                                 last_token_ms=max((r["token_times_ms"][-1] for r in rows), default=None)))
        for row in rows:
            first = row["admissions"][0]
            if first["epoch"] != 0:
                raise ValueError("missing first worker admission")
            first_gpu += first["gpu_hit_pages"]
            first_cpu += first["cpu_hit_pages"]
            rid = row["id"]
            request = window[rid]
            changed_lanes += int(natural[rid] != lane)
            cache.run(rid,request.input_length,request.output_length,request.page_keys(include_last_full=True))
    aligned_counts = aligned[0].finish()
    aligned_counts.update(aligned[1].finish())
    stats = item["stats"]
    stores = sum(c.get("d2h_pages",0) for c in stats["cpu_cache_by_replica"])
    real = dict(gpu_hits=first_gpu, restores=first_cpu, stores=stores)
    return dict(dataset=dataset, trial=item["trial"],arm=arm,completed=len(natural),
                reassigned_vs_serial=changed_lanes, extra_worker_admissions=stats["total_admissions"]-len(natural),
                actual_first_hits_and_total_stores=real,
                actual_all_gpu_hits=stats["all_admissions_gpu_hit_pages"],
                actual_all_restores=stats["all_admissions_cpu_hit_pages"],
                worker_lanes=worker_lanes,
                serial={k:expected[k] for k in real},
                serial_at_actual_lane_and_admission_order={k:aligned_counts[k] for k in real},
                actual_minus_aligned={k:v-aligned_counts[k] for k,v in real.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    cases = []
    for dataset in ("conversation","toolagent"):
        directory = args.study/"gpu"/dataset/"runs"
        for path in sorted(directory.glob("160-*-*.json.gz")):
            cases.append(compare(args.study,dataset,path))
    grid = {(c["dataset"],c["arm"],c["trial"]) for c in cases}
    wanted = {(s,a,r) for s in ("conversation","toolagent") for a in ("off","all","selective") for r in range(1,5)}
    if len(cases) != len(wanted) or grid != wanted:
        raise ValueError(f"external real-GPU matrix incomplete: missing {sorted(wanted-grid)}")
    output = args.study/"gpu-vs-serial.json"
    if args.write:
        output.write_text(json.dumps(cases,indent=2)+"\n",encoding="utf8")
    elif json.loads(output.read_bytes()) != cases:
        raise ValueError("GPU-versus-serial comparison changed")
    print("OK: 24 external paired GPU runs compared with serial and lane-aligned ledgers")


if __name__ == "__main__":
    main()
