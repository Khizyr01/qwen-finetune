import json, random
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-4B"
SEED = 42
N_TRAIN, N_EVAL, N_TEST = 4000, 200, 200
MAX_LEN = 512  # drop sequences of length greater than 512

SYSTEM_PROMPT = ("You are a SQL generator. Given a database schema and a question, "
          "reply with only a valid SQL query. No explanations, no markdown.")

tokenizer = AutoTokenizer.from_pretrained(MODEL)
assert tokenizer.eos_token == "<|im_end|>", f"Unexpected EOS: {tokenizer.eos_token}"


def build(sq):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"Schema: {sq['context']}\n\nQuestion: {sq['question']}"
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    completion = sq['answer'] + tokenizer.eos_token

    return {
        "prompt": prompt,
        "completion": completion,
        "question": sq["question"],
        "context": sq["context"],
        "answer": sq["answer"]
    }


def n_token(sq):
    return len(tokenizer(sq['prompt'] + sq['completion'], add_special_tokens=False)['input_ids'])


if __name__ == "__main__":
    dataset = load_dataset("b-mc2/sql-create-context", split='train') # load the dataset and split for train

    # split the data by schema
    rng = random.Random(SEED)
    ctx = sorted(set(dataset['context']))
    rng.shuffle(ctx)
    test_set = set(ctx[:300])
    eval_set = set(ctx[300:450])

    buckets = {
        'train': [],
        'test': [],
        'eval': []
    }

    for sq in dataset:
        if sq['context'] in test_set:
            buckets['test'].append(sq)
        elif sq['context'] in eval_set:
            buckets['eval'].append(sq)
        else:
            buckets['train'].append(sq)

    for name, n in [("train", N_TRAIN), ('test', N_TEST), ('eval', N_EVAL)]:
        rows = buckets[name]
        rng.shuffle(rows)
        rows = [build(e) for e in rows[:int(n * 1.3)]]  # build rows
        lens = [n_token(l) for l in rows]  # calculate length for each sequence
        kept = [row for row, l in zip(rows, lens) if l <= MAX_LEN][:n]  # keep only the sequences of length 512 or less

        with open(f"{name}.jsonl", "w") as writer:
            for row in kept:
                writer.write(json.dumps(row) + "\n")
