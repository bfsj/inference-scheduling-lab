import json
import time
import unittest

from replay import TRACE
from report import p95, summarize, token_ids
from runtime import complete, parse_event


class Response:
    status = 200

    def __init__(self, lines):
        async def read():
            for line in lines:
                yield b"data: " + line.encode() + b"\n"
        self.content = read()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class Session:
    def __init__(self, lines):
        self.lines = lines

    def post(self, url, json):
        return Response(self.lines)


class TestClient(unittest.IsolatedAsyncioTestCase):
    async def test_sse(self):
        req = {"id":0,"max_tokens":2,"token_ids":[10,11,12]}
        lines = [json.dumps({"choices":[{"token_ids":[x]}]}) for x in (0, 31)]
        lines += [json.dumps({"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}), "[DONE]"]
        r = await complete(Session(lines), "", req, time.perf_counter())
        self.assertEqual([e[1] for e in r["events"]], [[0],[31]])
        with self.assertRaises(ValueError):
            await complete(Session(lines[:-1]), "", req, time.perf_counter())
        with self.assertRaises(RuntimeError):
            parse_event('{"error":"bad request"}')

    def test_full_trace(self):
        trace = json.loads(TRACE.read_bytes())["requests"]
        rows = [dict(id=r["id"], input_tokens=len(r["token_ids"]), lag_ms=1,
                     events=[[250+100*i,[i]] for i in range(r["max_tokens"])],
                     usage={"completion_tokens":r["max_tokens"]}, e2e_ms=13000, start=0, end=13) for r in trace]
        self.assertEqual(summarize(rows,trace)["passed"], 64)
        original = token_ids(rows[0])
        pair = rows[0]["events"][-2:]
        rows[0]["events"][-2:] = [[pair[1][0],pair[0][1]+pair[1][1]]]
        with self.assertRaises(ValueError):
            summarize(rows,trace)
        sse = summarize(rows,trace,sse=True)
        self.assertEqual((sse["merged_streams"],sse["merged_events"],sse["passed"]), (1,1,63))
        self.assertEqual(original,token_ids(rows[0]))
        rows[0]["events"][-1:] = pair
        rows[0]["events"][-1][0] += 1
        rows[4]["lag_ms"] = 51
        stats = summarize(rows,trace)
        self.assertFalse(stats["valid_arrival"])
        self.assertEqual(stats["passed"], 63)
        rows[0]["events"][0][1].append(1)
        with self.assertRaises(ValueError):
            summarize(rows,trace,sse=True)
        with self.assertRaises(ValueError):
            summarize(rows,trace)
        with self.assertRaises(ValueError):
            summarize(rows[1:],trace)
        self.assertEqual(p95(range(1,21)),19)
