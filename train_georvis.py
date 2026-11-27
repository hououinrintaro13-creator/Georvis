import sys
import os
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

# Import GPT architecture & weight downloader from Chapter 5
ch05_path = os.path.join(os.path.dirname(__file__), "LLMs-from-scratch", "ch05", "01_main-chapter-code")
sys.path.append(ch05_path)

from previous_chapters import GPTModel
from gpt_download import download_and_load_gpt2

# 1. Custom Instruction Dataset (Teach Georvis its identity & Q&A skills!)
# You can add as many custom Q&A pairs here as you want!
INSTRUCTION_DATA = [
    {"instruction": "Who are you?", "input": "", "output": "I am Georvis, an AI assistant built from scratch in PyTorch."},
    {"instruction": "What is your name?", "input": "", "output": "My name is Georvis."},
    {"instruction": "Who created you?", "input": "", "output": "I was created and trained by my developer in the Georvis project."},
    {"instruction": "Explain what an LLM is in simple terms.", "input": "", "output": "A Large Language Model (LLM) is a neural network trained on vast amounts of text to understand patterns and generate human-like responses."},
    {"instruction": "Give me three tips for learning Python.", "input": "", "output": "1. Practice writing code every day.\n2. Build small real-world projects.\n3. Read error messages carefully to debug step by step."},
    {"instruction": "What is the capital of the Philippines?", "input": "", "output": "The capital of the Philippines is Manila."},
    {"instruction": "Convert this sentence to uppercase.", "input": "hello world", "output": "HELLO WORLD"},
    {"instruction": "Write a short motivational quote.", "input": "", "output": "Consistency beats intensity—keep building one step at a time."},
    {"instruction": "Summarize the benefits of virtual environments in Python.", "input": "", "output": "Virtual environments isolate project dependencies, prevent version conflicts, and keep your global Python installation clean."},
    {"instruction": "How do you work?", "input": "", "output": "I use a Transformer decoder architecture with multi-head self-attention to predict the most helpful next tokens in a conversation."}
]

def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.encoded_texts = []
        for entry in data:
            full_text = format_input(entry) + f"\n\n### Response:\n{entry['output']}<|endoftext|>"
            self.encoded_texts.append(tokenizer.encode(full_text, allowed_special={"<|endoftext|>"}))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.encoded_texts)

def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy() + [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)

def assign(left, right):
    return torch.nn.Parameter(torch.tensor(right))

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])
    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split((params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split((params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(gpt.trf_blocks[b].att.out_proj.weight, params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(gpt.trf_blocks[b].att.out_proj.bias, params["blocks"][b]["attn"]["c_proj"]["b"])
        gpt.trf_blocks[b].ff.layers[0].weight = assign(gpt.trf_blocks[b].ff.layers[0].weight, params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(gpt.trf_blocks[b].ff.layers[0].bias, params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(gpt.trf_blocks[b].ff.layers[2].weight, params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(gpt.trf_blocks[b].ff.layers[2].bias, params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(gpt.trf_blocks[b].norm1.scale, params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(gpt.trf_blocks[b].norm1.shift, params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(gpt.trf_blocks[b].norm2.scale, params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(gpt.trf_blocks[b].norm2.shift, params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning Georvis on {device}...")

    GPT_CONFIG_124M = {
        "vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
        "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": True
    }

    _, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
    model = GPTModel(GPT_CONFIG_124M)
    load_weights_into_gpt(model, params)
    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = InstructionDataset(INSTRUCTION_DATA, tokenizer)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=lambda b: custom_collate_fn(b, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    epochs = 8

    start_time = time.time()
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for inputs, targets in loader:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "georvis_sft.pth")
    print(f"\nTraining complete in {time.time() - start_time:.1f}s! Saved fine-tuned brain to 'georvis_sft.pth'.")

if __name__ == "__main__":
    train()