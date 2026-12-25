"""End-to-end, CPU-only packing and logits smoke test using a two-layer HF Qwen3."""
from pathlib import Path
import tempfile
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config,Qwen3ForCausalLM
from model import quantize,evaluate,qwen_config


def main():
    torch.manual_seed(298)
    cfg=Qwen3Config(vocab_size=256,hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=64,tie_word_embeddings=True)
    cfg._attn_implementation="sdpa"
    model=Qwen3ForCausalLM(cfg).eval().bfloat16()
    device=torch.device("cpu")
    cal=torch.randint(0,256,(4,256))
    held=torch.randint(0,256,(2,256))
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)
        save_file({name:w.contiguous() for name,w in model.state_dict().items() if name!="lm_head.weight"},
                  p/"model.safetensors")
        for x in ("tokenizer.json","tokenizer_config.json","generation_config.json",
                   "merges.txt","vocab.json","LICENSE"):
            (p/x).write_text("{}")
        cfg.save_pretrained(p)
        cfg=qwen_config(p)
        converted=quantize(p,p,cfg,cal,device)
        assert len(converted["layers"])==2
        result=evaluate(dict(bf16=p,gptq=p/"gptq",rtn=p/"rtn"),cfg,held,device)
        assert len(result["documents"])==3
        with torch.inference_mode():
            logits=model(held,use_cache=False).logits[:,:-1,:].float()
            ref=torch.nn.functional.cross_entropy(logits.flatten(0,1),held[:,1:].flatten())
        observed=sum(r[0] for r in result["documents"]["bf16"])/510
        print("BF16 held NLL",observed,"HF reference",float(ref))
        assert abs(observed-float(ref))<1e-5
        print("CPU_TOY_OK")


if __name__=="__main__":
    main()
