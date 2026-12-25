"""Serve unmodified vLLM 0.32.0 with the stock scheduler. K2 also loads a graph observer."""
from pathlib import Path
import json,os,time,sys,asyncio
from runtime import service,save,free_port,metadata,vllm_args
from bench import spec

HERE=Path(__file__).resolve().parent
def start(root,index,mode):
    modeldir=Path(os.environ['MODELS'])
    sub=root/(str(index)+'-'+mode)
    sub.mkdir()
    assert mode in ('base','k1','k2','dyn')
    arm=mode
    port=free_port()
    short=os.environ['TRACE']=='short'
    cmd=vllm_args(modeldir/'Qwen3-4B',port,2048,2048 if short else 32768,16,False)
    if not short:
        cmd[cmd.index('--gpu-memory-utilization')+1]='0.86'
        cmd+=['--block-size','16','--num-gpu-blocks-override','2560']
    cmd.remove('--enforce-eager')
    cmd+=['--seed','42','--async-scheduling']
    cfg=spec(arm,modeldir)
    if cfg:
        cmd+=['--speculative-config',json.dumps(cfg),'--per-request-spec-decode-metrics','detailed']
    if mode=='k2':
        os.environ.update(GRAPH_TRACE=str(sub/'graph.jsonl'),GRAPH_GATE=str(sub/'graph.on'))
        cmd+=['--worker-extension-cls','graph_count.Replay']
    save(sub/'config.json',dict(**metadata(modeldir/'Qwen3-4B'),ts=time.time(),cmd=cmd,
           mode=mode,arm=arm,cpu=sorted(os.sched_getaffinity(0)),flashinfer=os.getenv('VLLM_USE_FLASHINFER_SAMPLER')))
    print('start',mode,time.time(),flush=True)
    with service(['env','PYTHONPATH='+os.environ['PYTHONPATH']]+cmd,port,sub/'server.log') as url:
        print('ready',mode,time.time(),flush=True)
        if short:
            from traffic import run
            asyncio.run(run(url,sub,mode))
        else:
            from main import replay
            import moon
            save(root/'workload.json',dict(dataset=moon.dataset,inputs=moon.info))
            asyncio.run(replay(url,sub,[mode]))
    save(sub/'done.json',dict(ts=time.time()))
    print('done',mode,time.time(),flush=True)

if __name__=='__main__':
    import signal
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    dest=Path(sys.argv[1])
    for index,mode in enumerate(sys.argv[2:]):
        start(dest,index,mode)
    save(dest/'finished.json',dict(ts=time.time()))
