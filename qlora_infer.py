import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

print("Starting QLoRA inference script... \n")

# 0. 必要检查：必须有 CUDA GPU 可用（bitsandbytes 需要）
if not torch.cuda.is_available():
    raise SystemExit("QLoRA 推理需要可用的 CUDA GPU（bitsandbytes）。torch.cuda.is_available() 为 False，退出。")

# 1. 量化加载配置（4-bit NF4 推荐）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

# 2. 加载 base model（以 4-bit 加载）并让 transformers 自动分配设备
print("Loading base model in 4-bit (this uses bitsandbytes)... \n")
model = AutoModelForCausalLM.from_pretrained("gpt2", quantization_config=bnb_config, device_map="auto")

# 3. 加载 LoRA adapter（保持 adapter 单独文件夹，例如 'lora-customer-support'）
print("Loading LoRA adapter... \n")
# 替换成你实际保存 adapter 的目录名
adapter_dir = "qlora-adapter-dir" 
model = PeftModel.from_pretrained(model, adapter_dir)

# 4. 加载 tokenizer（与 base model 对应）
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT2 没有 pad_token，设置为 eos

# 5. 准备推理输入并移动到 model 所在设备
print("Start test... \n")
input_text = "Question: How can I contact support?"
inputs = tokenizer(input_text, return_tensors="pt")
# 把 inputs 移到模型所在 device（model.device 由 device_map 决定）
device = next(model.parameters()).device
inputs = {k: v.to(device) for k, v in inputs.items()}

# 6. 生成（你可以调整生成参数）
outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=False,
    pad_token_id=tokenizer.pad_token_id
)

# 7. 解码并清理输出（同你原有的 quick_clean_answer 逻辑）
def quick_clean_answer(text: str, prompt: str):
    if prompt in text:
        text = text.split(prompt)[-1]
    text = text.strip()
    if "Answer:" in text:
        text = text.split("Answer:")[1].strip()
    elif "A:" in text:
        text = text.split("A:")[1].strip()
    stop_markers = ["Question:", "Q:", "\nQ:", "\nQuestion:"]
    for m in stop_markers:
        if m in text:
            text = text.split(m)[0].strip()
    return text

decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
clean_answer = quick_clean_answer(decoded, prompt=input_text)

print("=== Raw output ===")
print(decoded)
print("\n=== Demo Answer ===")
print(clean_answer)
