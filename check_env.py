import torch
import torch, transformers, peft, trl, bitsandbytes, datasets

print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("transformers:", transformers.__version__)
print("peft:", peft.__version__, "| trl:", trl.__version__)
print("bitsandbytes:", bitsandbytes.__version__)
print("datasets:", datasets.__version__)

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
free, total = torch.cuda.mem_get_info()
print(f"VRAM free/total: {free/2**30:.2f} / {total/2**30:.2f} GiB")

# Tiny 4-bit test: confirms bitsandbytes actually works on your GPU
import bitsandbytes as bnb
layer = bnb.nn.Linear4bit(64, 64, quant_type="nf4", compute_dtype=torch.bfloat16).cuda()
x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
print("4-bit forward OK, output shape:", tuple(layer(x).shape))
