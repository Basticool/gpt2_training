import os, pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT  # your training model definition

# -------- user knobs --------
init_from   = 'resume'       # 'resume' or e.g. 'gpt2', 'gpt2-medium'
out_dir     = 'out'
start       = "What is the answer to life, the universe, and everything?"
num_samples = 3
max_new_tokens = 100
temperature = 0.8
top_k       = 50
seed        = 1337
device      = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype       = 'bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'float16'
compile     = False
# ----------------------------

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ---- load model ----
if init_from == 'resume':
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu')

    # build config from your saved dict (ignore unknown extras)
    saved_cfg = ckpt['config']
    cfg_fields = set(GPTConfig.__dataclass_fields__.keys())
    cfg = GPTConfig(**{k: saved_cfg[k] for k in saved_cfg if k in cfg_fields})

    model = GPT(cfg)

    # state dict may have prefixes from compile/DDP
    state_dict = ckpt['model_state_dict']
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith('_orig_mod.'): k = k[len('_orig_mod.'):]
        if k.startswith('module.'):    k = k[len('module.'):]
        cleaned[k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        print(f"[load_state_dict] missing: {len(missing)}, unexpected: {len(unexpected)}")
else:
    # from HF GPT-2 weights via your model wrapper
    model = GPT.from_pretrained(init_from, override_args={'dropout': 0.0})

model.to(device)
model.eval()
if compile:
    model = torch.compile(model)

# ---- tokenizer / encode-decode ----
# If your dataset had a meta.pkl with custom stoi/itos, load it; else default to GPT-2 BPE
load_meta = False
meta_path = None
if init_from == 'resume' and isinstance(ckpt, dict) and 'config' in ckpt and 'dataset' in ckpt['config']:
    meta_path = os.path.join('data', ckpt['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)

if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    print("No meta.pkl found, using GPT-2 BPE (tiktoken).")
    enc = tiktoken.get_encoding("gpt2")
    GPT2_NVOCAB = enc.n_vocab  # 50257
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# ---- simple generator (doesn't require model.generate) ----
@torch.inference_mode()
def generate(idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        # if using GPT-2 BPE with padded vocab (e.g., 50304), mask IDs >= 50257
        if 'enc' in globals() and model.config.vocab_size > enc.n_vocab:
            logits[:, enc.n_vocab:] = -float('inf')

        if top_k is not None:
            v, _ = torch.topk(logits, k=top_k)
            logits[logits < v[:, [-1]]] = -float('inf')

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    return idx

# ---- prepare prompt ----
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()

start_ids = encode(start)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, :]

# ---- sample ----
with torch.no_grad(), ctx:
    for k in range(num_samples):
        y = generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        print(decode(y[0].tolist()))
        print('---------------')
