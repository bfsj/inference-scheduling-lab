"""Linux host pressure sidecar. Per-card admission always uses NVML."""
import csv,os,sys,time
from pathlib import Path
job=Path('/proc')/str(int(sys.argv[1]))
with Path(sys.argv[2]).open('x',newline='',buffering=1) as f:
    c=csv.writer(f)
    c.writerow(['unix_s','load_1m','io_some_avg10','io_full_avg10','cpu_some_avg10','memory_some_avg10'])
    while job.is_dir():
        row={}
        for what in ('io','cpu','memory'):
            try:
                for line in Path('/proc/pressure',what).read_text().splitlines():
                    key,m,*_=line.split()
                    row[what+'_'+key]=float(m.split('=')[1])
            except (OSError,ValueError):pass
        c.writerow([time.time(),os.getloadavg()[0]]+[row.get(k) for k in ('io_some','io_full','cpu_some','memory_some')])
        time.sleep(1)
