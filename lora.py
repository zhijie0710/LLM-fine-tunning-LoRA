import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
import json
from datasets import Dataset

with open("faq_data.json", "r") as f:
    train_data = json.load(f)
print("load dataset... \n")
dataset = Dataset.from_list(train_data)


# 选小模型，CPU 可行
model_name = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # GPT2 没有 pad_token

print("initialize LoRA... \n")
# LoRA 配置
lora_config = LoraConfig(
    r=4,                # LoRA rank
    lora_alpha=16,
    target_modules=["c_attn"],  # GPT2 注意力层
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.to(torch.device("cpu"))

def tokenize_function(example):
    # 拼接 input 和 output 作为训练文本
    full_text = example["input"] + " " + example["output"]
    tokenized = tokenizer(full_text, truncation=True, padding="max_length", max_length=64)
    tokenized["labels"] = tokenized["input_ids"].copy()  # ✅ 添加 labels
    return tokenized

tokenized_dataset = dataset.map(tokenize_function)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)


training_args = TrainingArguments(
    output_dir="./lora-customer-support",
    per_device_train_batch_size=1,  # CPU 内存有限
    num_train_epochs=2,
    learning_rate=3e-4,
    logging_steps=1,
    save_steps=10
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator 
)
print("start training... \n")
trainer.train()
print("save model... \n")
model.save_pretrained("lora-customer-support")