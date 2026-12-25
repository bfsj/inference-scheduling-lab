def spec(arm,models):
    if arm=='base':return None
    config=dict(method="draft_model",model=str(models/'Qwen3-0.6B'),
                num_speculative_tokens=4 if arm=='dyn' else int(arm[1:]))
    if arm=='dyn':
        config['num_speculative_tokens_per_batch_size']=[[1,1,4],[2,4,2],[5,8,1],[9,16,0]]
    return config
