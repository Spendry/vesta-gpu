"""
smollm.vst on the GPU: SmolLM2-135M (Llama shape) from HF weights, one kernel per step.

    m = VestaSmolLM(hf, dtype='f16', batch=8, tmax=1024)
    m.reset(); m.x.copy_(tok); m.t.fill_(p); m.step()     # one decode step
    m.logits(), m.next()                                    # views, no sync

Same lowering and launch as gpt2.py. Only the residue names and shapes differ.
"""
import torch
from .lower import lower
from .launch import Kernel, TORCH_DT
from . import PROGRAMS

L, KV, E, D = 30, 3, 64, 576

def smollm_weights(hf):
    sd = hf.state_dict()
    st = lambda n, tr=True: torch.stack([sd[f'model.layers.{l}.{n}'].T if tr else sd[f'model.layers.{l}.{n}']
                                         for l in range(L)])
    # q|k|v and gate|up joined along the output, as GPT-2's c_attn already is: one tile each
    qkvw = torch.cat([st('self_attn.q_proj.weight'), st('self_attn.k_proj.weight'), st('self_attn.v_proj.weight')], 2)
    guw = torch.cat([st('mlp.gate_proj.weight'), st('mlp.up_proj.weight')], 2)
    return dict(wte=sd['model.embed_tokens.weight'], nw=sd['model.norm.weight'],
                inw=st('input_layernorm.weight', False), pnw=st('post_attention_layernorm.weight', False),
                qkvw=qkvw, ow=st('self_attn.o_proj.weight'), guw=guw, dw=st('mlp.down_proj.weight'))

class VestaSmolLM:
    def __init__(self, hf, dtype='f16', batch=1, tmax=1024, feedback=True, program=PROGRAMS / 'smollm.vst', timing=False, blocks_per_sm=None):
        tdt = TORCH_DT[dtype]
        self.W = {k: v.detach().to('cuda', tdt).contiguous() for k, v in smollm_weights(hf).items()}
        self.B, self.tmax = batch, tmax
        self.keys = torch.zeros(batch, L, tmax, KV, E, device='cuda', dtype=tdt)
        self.vals = torch.zeros(batch, L, tmax, KV, E, device='cuda', dtype=tdt)
        self.x = torch.zeros(batch, dtype=torch.int32, device='cuda')
        self.t = torch.zeros(1, dtype=torch.int32, device='cuda')
        R = {'x': self.x, 't': self.t, **self.W, 'keys': self.keys, 'vals': self.vals}
        spec = {n: ((), 'i32') if n == 't' else (tuple(v.shape), {torch.int32: 'i32', torch.float16: 'f16',
                                                                   torch.float32: 'f32'}[v.dtype]) for n, v in R.items()}
        self.low = lower(open(program, encoding='utf-8').read(), spec, axis_max={'s': tmax}, batch=batch,
                         per_token=('x', 'keys', 'vals'), outputs=('logit', 'next'),
                         feedback={'x': 'next', 't': 1} if feedback else None, timing=timing)
        self.k = Kernel(self.low, blocks_per_sm=blocks_per_sm)
        self.k.bind(R)
        self.weight_bytes = sum(v.numel() * v.element_size() for v in self.W.values())

    def reset(self):
        self.keys.zero_(); self.vals.zero_(); self.t.zero_()

    def step(self): self.k.launch()
    def logits(self): return self.k.view('logit')
    def next(self): return self.k.view('next')

    def kv_bytes(self, n_ctx):
        return 2 * L * self.B * n_ctx * KV * E * self.keys.element_size()
