import sys
import os
import torch
import tiktoken
import gradio as gr

ch05_path = os.path.join(os.path.dirname(__file__), "LLMs-from-scratch", "ch05", "01_main-chapter-code")
sys.path.append(ch05_path)

from previous_chapters import GPTModel

GPT_CONFIG_124M = {
    "vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
    "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": True
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = tiktoken.get_encoding("gpt2")

model = GPTModel(GPT_CONFIG_124M)
if os.path.exists("georvis_sft.pth"):
    model.load_state_dict(torch.load("georvis_sft.pth", map_location=device, weights_only=True))
    print("Loaded fine-tuned Georvis brain (georvis_sft.pth)!")
else:
    raise FileNotFoundError("Run 'python train_georvis.py' first to create georvis_sft.pth!")

model.to(device)
model.eval()

def generate(model, idx, max_new_tokens, context_size, temperature=0.7, top_k=40, eos_id=50256):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)
    return idx

def chat_with_georvis(message, history, temperature, max_tokens):
    prompt = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{message}\n\n### Response:\n"
    )
    encoded = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    idx = torch.tensor(encoded).unsqueeze(0).to(device)

    token_ids = generate(
        model=model,
        idx=idx,
        max_new_tokens=int(max_tokens),
        context_size=GPT_CONFIG_124M["context_length"],
        temperature=float(temperature),
        top_k=40
    )

    full_text = tokenizer.decode(token_ids.squeeze(0).tolist())
    reply = full_text[len(prompt):].replace("<|endoftext|>", "").strip()
    return reply

demo = gr.ChatInterface(
    fn=chat_with_georvis,
    title="Georvis AI",
    description="Your custom instruction-finetuned LLM built from scratch in PyTorch.",
    additional_inputs=[
        gr.Slider(minimum=0.0, maximum=1.5, value=0.7, step=0.1, label="Creativity (Temperature)"),
        gr.Slider(minimum=20, maximum=250, value=100, step=10, label="Max Response Length (Tokens)")
    ],
    examples=[
        ["Who are you?", 0.3, 80],
        ["Give me three tips for learning Python.", 0.7, 120],
        ["Explain what an LLM is in simple terms.", 0.5, 100]
    ]
)

if __name__ == "__main__":
    demo.launch()