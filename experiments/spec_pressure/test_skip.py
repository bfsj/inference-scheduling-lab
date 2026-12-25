"""CPU-only tests for the drain policy, including a fake V1 worker."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from skip import guard, _proposal


def config():
    return NS(
        scheduler_config=NS(async_scheduling=True), use_v2_model_runner=False,
        speculative_config=NS(method='draft_model', disable_padded_drafter_batch=False),
        cache_config=NS(enable_prefix_caching=False), kv_transfer_config=None,
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1))


def scheduled(k, ids, done=()):
    return NS(num_spec_tokens_to_schedule=k,
              num_scheduled_tokens={rid:1 for rid in ids},
              scheduled_spec_decode_tokens={rid:[17,19] for rid in ids},
              finished_req_ids=set(done))


class Drain(unittest.TestCase):
    def setUp(self):
        self.scheduler=NS(requests={'a':object(), 'b':object()}, vllm_config=config())
        self.worker=NS(requests=self.scheduler.requests, vllm_config=config(),
                       input_batch=NS(req_ids=['a']), discard_request_mask=NS(gpu='mask'),
                       _copy_valid_sampled_token_count=Mock(),
                       drafter=NS(prepare_next_token_ids_padded=Mock(return_value=('next','count'))))
        self.original=Mock(return_value=NS(shape=(1,2)))

    def step(self, out):
        self.worker.input_batch.req_ids=list(out.num_scheduled_tokens)
        return _proposal(self.worker, out, 'sampled', self.original, lambda n,_:NS(shape=(n,0)))

    def test_disabled_preserves_stock_zero_and_positive(self):
        for k in (0,2):
            out=scheduled(k,'a')
            self.assertFalse(guard(self.scheduler,out)['skip_requested'])
            self.assertEqual(out.num_spec_tokens_to_schedule,k)
            self.assertFalse(self.step(out)[1]['skip'])
        self.assertEqual(self.original.call_count,2)

    def test_skip_preserves_current_verification_and_target_progress(self):
        out=scheduled(0,'ab')
        result=guard(self.scheduler,out,True)
        self.assertEqual(result['skip_debt'],2)
        self.assertFalse(result['skip_forced'])
        self.assertEqual(out.scheduled_spec_decode_tokens['a'],[17,19])
        values,record=self.step(out)
        self.assertEqual(values.shape,(2,0))
        self.assertTrue(record['skip'])
        self.worker._copy_valid_sampled_token_count.assert_called_once_with('next','count')
        self.assertEqual(record['seq'],result['skip_seq'])
        self.original.assert_not_called()

    def test_paused_newcomer_and_recovery(self):
        out=scheduled(0,'a')
        guard(self.scheduler,out,True)
        self.step(out)
        # Pausing a must not be treated as finishing it.
        out=scheduled(2,'b')
        self.assertTrue(guard(self.scheduler,out,True)['skip_forced'])
        self.assertEqual(out.num_spec_tokens_to_schedule,0)
        self.step(out)
        # Finishing a cannot repair b's draft cache.
        del self.scheduler.requests['a']
        out=scheduled(1,'b','a')
        self.assertTrue(guard(self.scheduler,out,True)['skip_forced'])
        self.step(out)
        del self.scheduler.requests['b']
        out=scheduled(2,[],'b')
        self.assertFalse(guard(self.scheduler,out,True)['skip_requested'])
        self.scheduler.requests['c']=object()
        out=scheduled(2,'c')
        self.assertTrue(guard(self.scheduler,out,True)['skip_resumed'])
        self.assertEqual(self.step(out)[1]['worker_debt'],0)
        self.original.assert_called_once()

    def test_abort_and_same_id_reuse(self):
        out=scheduled(0,'a')
        guard(self.scheduler,out,True)
        self.step(out)
        self.scheduler.requests['a']=object()
        out=scheduled(2,'a','a')
        self.assertTrue(guard(self.scheduler,out,True)['skip_resumed'])
        self.assertFalse(self.step(out)[1]['skip'])

    def test_worker_fails_closed(self):
        out=scheduled(0,'a')
        with self.assertRaisesRegex(RuntimeError,'marker'):
            self.step(out)
        guard(self.scheduler,out,True)
        self.step(out)
        out=scheduled(2,'a')
        with self.assertRaisesRegex(RuntimeError,'drain'):
            guard(self.scheduler,out,False)
        out._skip_marker=(3,False)
        with self.assertRaisesRegex(RuntimeError,'missing draft'):
            self.step(out)
        self.original.assert_not_called()

    def test_reject_unsafe_configuration(self):
        for section,field,value in (
                ('cache_config','enable_prefix_caching',True),
                ('parallel_config','data_parallel_size',2),
                ('scheduler_config','async_scheduling',False)):
            cfg=self.scheduler.vllm_config=config()
            setattr(getattr(cfg,section),field,value)
            with self.assertRaisesRegex(RuntimeError,'local V1'):
                guard(self.scheduler,scheduled(0,'a'),True)

if __name__=='__main__':
    unittest.main()
