# qwen-finetune
## Install WSL2 + Ubuntu (Powershell @ Admin)
wsl --install -d Ubuntu-24.04

## Update WSL (if required)
wsl --update
wsl -l -v

## Raise WSL's memory limit (Windows)
create a file in: C:\Users\<YourName>\.wslconfig
file content:
```
[wsl2]
memory=10GB
swap=16GB
processors=8

[experimental]
autoMemoryReclaim=gradual
```

Run "wsl --shutdown" to apply.

## Verify GPU
nvidia-smi

## System packages and project folder
sudo apt update && sudo apt install -y build-essential git python3-venv python3-pip tmux
mkdir -p ~/finetune && cd ~/finetune

## Python Virtual Environment
python3 -m venv ~/venvs/ft
source ~/venvs/ft/bin/activate
pip install -U pip
pip install torch

## Install dependencies
pip install transformers peft trl bitsandbytes datasets accelerate huggingface_hub tensorboard

## Download the Model
hf download Qwen/Qwen3-4B

## Confirm the Model downloaded
ls -lLh ~/.cache/huggingface/hub/models--Qwen--Qwen3-4b/snapshots/*/  # should output "7.6G"

## Dataset
b-mc2/sql-create-context
