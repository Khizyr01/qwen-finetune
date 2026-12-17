import json
import torch
from peft import LoraConfig
from prepare_data import MODEL, tokenizer
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# load data train and eval data
cols = ["prompt", "completion"]
train_ds = load_dataset("json", data_files="train.jsonl").select_columns(cols)["train"]
eval_ds = load_dataset("json", data_files="eval.jsonl").select_columns(cols)["train"]

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    quantization_config=bnb,
    dtype=torch.bfloat16,
    device_map={"": 0}
)

model.config.use_cache=False  # not for gradient checkpointing
print(f"VRAM after load: {torch.cuda.memory_allocated()/2**30:.2f} GiB")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.5,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]
)

# training configuration

train_config = SFTConfig(
    output_dir="outputs/qwen3-4b-sql",
    max_length=256,
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_step=4,
    per_device_eval_batch_size=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=12,
    weight_decay=0.01,
    max_grad_norm=1.0,
    optim="paged_adamw_8bit",
    bf16=True,
    gradient_checkpointing=True,
    gradients_checkpointing_kwargs={"use_reentrant": True},
    completion_only_loss=True,
    packing=False,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=3,
    logging_Steps=5,
    report_to="tensorboard",
    seed=42
)

trainer = SFTTrainer(
    model=model,
    args=train_config,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
    peft_config=lora_config
)

trainer.train()
trainer.save_model("outputs/qwen3-4b-sql/final")
