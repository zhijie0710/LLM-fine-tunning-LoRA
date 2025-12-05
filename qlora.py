import json
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
# pip install transformers==4.36.2 peft==0.10.0 bitsandbytes==0.41.3 accelerate==0.25.0 datasets



# QLoRA 需要 bitsandbytes 的量化配置（BitsAndBytesConfig），并须在注入 LoRA 前调用 prepare_model_for_kbit_training

# --- 检查 GPU（QLoRA 必须有 CUDA GPU）
if not torch.cuda.is_available():
    raise SystemExit("QLoRA requires a CUDA GPU (bitsandbytes). torch.cuda.is_available() is False. Abort.")

# 1. 加载数据
print("Loading data... \n")
with open('faq_data.json') as file:
    data = json.load(file)  # list of {"input":..., "output":...}

# 2. 量化配置（4-bit NF4 推荐）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
) 
# 指定使用 NF4 + double quant，这是 QLoRA 推荐的稳定配置

# 3. 选择 base model 并以 4-bit 加载（device_map='auto' 自动分配 GPU）
print("Loading base model in 4-bit... \n")
# 让 transformers 在加载时以 4-bit 量化格式载入权重并自动分配设备。
model = AutoModelForCausalLM.from_pretrained("gpt2", quantization_config=bnb_config, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT2 没有 pad_token

# 4. 准备模型以支持 k-bit 训练（必须在注入 LoRA 前调用）
# 在注入 LoRA 之前，调用准备函数（新增）：这一步调整模型的内部缓冲/dtype，使其能在 k-bit 下稳定训练（必须在 get_peft_model 之前）。
print("prepare model for k-bit training... \n")
model = prepare_model_for_kbit_training(model)

# 5. 配置 LoRA（在量化场景通常把 r 适度调大）
print("initialize LoRA... \n")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 6. 注入 LoRA
model = get_peft_model(model, lora_config)
# 把模型放到设备（device_map='auto' 已经分配，但确保）
# model.to('cuda')  # 不需要显式全部移动，device_map='auto' 已处理

# 7. 构建 Dataset
dataset = Dataset.from_list(data)

# 8. Tokenize（注意先设置 tokenizer.pad_token）
def tokenize_func(example):
    # 建议使用明确的 prompt 格式，训练更稳定
    full_text = f"Question: {example['input']}\nAnswer: {example['output']}"
    tokenized = tokenizer(full_text, truncation=True, padding="max_length", max_length=64)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized
# **务必** remove original columns，保证输出字段干净, 保证 tokenized_dataset 只包含 input_ids/attention_mask/labels 等 Trainer 需要的字段
tokenized_dataset = dataset.map(tokenize_func, remove_columns=dataset.column_names)

# 9. Data collator & TrainingArguments
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./qlora-fqa",
    num_train_epochs=2,
    per_device_train_batch_size=1,  # single-GPU small batch
    learning_rate=2e-4,
    logging_steps=1,
    save_steps=10,
    optim="adamw_torch"  # 可选：在 some setups 下推荐使用 accelerate 的优化器策略
)

# 10. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

# 11. 开始训练
print("start training... \n")
trainer.train()

# 12. 只保存 adapter
print("save adapter... \n")
model.save_pretrained("qlora-adapter-dir")


# 如果想在没有 PEFT 支持的环境部署，或者导出成量化格式（如 GGUF / GPTQ）给第三方用，必须 merge再保存。
# print("merge and save full model... \n")
# merged_model = model.merge_and_unload()
# merged_model.save_pretrained("qlora-merged-dir")

print("Done.")