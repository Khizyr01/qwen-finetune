import json
from prepare_data import tokenizer

row = json.loads(open("train.jsonl").readline())

p_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
c_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
joint_input_ids = tokenizer(row["prompt"] + row["completion"], add_special_tokens=False)["input_ids"]

labels = [-100] * len(p_ids) + c_ids  ## would be masked as
print(f"tokens: {len(joint_input_ids)} total | {len(p_ids)} masked | {len(c_ids)} trained")  # defines boundary prompt | completion
print(f"trained tokens: {[tokenizer.decode(token) for token in labels if token != -100]}")
print(f"eos: {tokenizer.eos_token_id} | pad: {tokenizer.pad_token, tokenizer.pad_token_id}")