from peft import PeftModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,DataCollatorForLanguageModeling,StoppingCriteria, StoppingCriteriaList
from peft import LoraConfig, get_peft_model
import json
from datasets import Dataset


# 加载原模型
print("load model... \n")
model = AutoModelForCausalLM.from_pretrained("gpt2")
# 加载 LoRA adapter
# model = PeftModel.from_pretrained(model, "lora-customer-support")
model = PeftModel.from_pretrained(model, "lora-fqa")
model.to(torch.device("cpu"))
# 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT2 没有 pad_token

# 测试问题
print("start test... \n")
input_text = "Question: How can I contact support?"
inputs = tokenizer(input_text, return_tensors="pt").to(torch.device("cpu"))


output = model.generate(
    **inputs,
    max_new_tokens=50,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id
)


def quick_clean_answer(text: str, prompt: str):
    # 去掉 prompt 原始问题
    if prompt in text:
        text = text.split(prompt)[-1]

    text = text.strip()

    # 如果有 Answer:，从这里开始
    if "Answer:" in text:
        text = text.split("Answer:")[1].strip()
    elif "A:" in text:
        text = text.split("A:")[1].strip()

    # 截断多余问答
    stop_markers = ["Question:", "Q:", "\nQ:", "\nQuestion:"]
    for m in stop_markers:
        if m in text:
            text = text.split(m)[0].strip()

    return text

decoded = tokenizer.decode(output[0], skip_special_tokens=True)
clean_answer = quick_clean_answer(decoded, prompt=input_text)

print("=== Raw output ===")
print(decoded)

print("\n=== Demo Answer ===")
print(clean_answer)