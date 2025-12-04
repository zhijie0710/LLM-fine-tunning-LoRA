import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import Dataset


# 1.准备好数据，加载数据
print("Loading data... \n")
with open('faq_data.json') as file:
    # data = file.read() # 这样只能变成str数据类型
    data = json.load(file) # 这样可以加载成list数据类型

# 2.选择好一个base model， 加载模型
model = AutoModelForCausalLM.from_pretrained('gpt2')
tokenizer = AutoTokenizer.from_pretrained('gpt2')
 # GPT2 默认没有 pad_token,但是 DataCollator 或 batch padding 需要一个 pad token
tokenizer.pad_token = tokenizer.eos_token

# 3.配置LoRA
print("initialize LoRA... \n")
lora_config = LoraConfig(
    r = 4,
    lora_alpha = 16,
    target_modules = ['c_attn'],
    lora_dropout = 0.05,
    bias = 'none',
    task_type = 'CAUSAL_LM'
)

# 4.构建训练集 Dataset
dataset = Dataset.from_list(data)

# 5.加载模型 + 注入LoRA
model = get_peft_model(model, lora_config)
model.to(torch.device('cpu'))

# 6.训练
 #准备trainer
 # Dataset 列名是 input 和 output, Trainer 期望的列名却是 input_ids、labels 等,所以需要map 时把 input + output 转成模型能用的列
def tokenize_func(example):
    full_text = example['input'] + ' ' + example['output']
    tokenized = tokenizer(full_text, truncation = True, padding='max_length',max_length=64)
    tokenized['labels'] = tokenized['input_ids'].copy()
    return tokenized
# dataset = dataset.map(tokenize_func) # 这里如果继续用dataset这个名称，会导致map 后的结果覆盖原 dataset，
# map 没设置 remove_columns=False，导致所有原始列被删掉后，Tokenizer 输出只包含 input_ids，
# 而少了 attention_mask / labels / 列也不一致，Trainer 自动补齐 pad 时行为不同，训练结果会偏掉。

tokenized_dataset = dataset.map(tokenize_func) # 把结果放进新变量就不会产生以上问题。

training_args = TrainingArguments(
    output_dir = './lora-fqa',
    num_train_epochs = 2,
    per_device_train_batch_size = 1,
    learning_rate = 2e-4,
    logging_steps = 1,
    save_steps  = 10 
)
data_collator = DataCollatorForLanguageModeling(tokenizer = tokenizer, mlm=False)

trainer = Trainer(
    model = model, # 加载已注入LoRA的模型
    args = training_args,
    train_dataset = tokenized_dataset,
    data_collator = data_collator
)

 #调用train()方法
print("start training... \n")
trainer.train()

# 7.保存与合并LoRA
 # 只保存 LoRA 权重，不修改原模型
print("save model... \n")
model.save_pretrained('lora-fqa') 



 # 把 LoRA 权重合并到原模型以后再保存,把 LoRA adapter 的权重直接合并到原模型权重里,生成一个完整的 GPT2 模型（不依赖 PEFT）
 # 推理时不用 PEFT,可直接用 AutoModelForCausalLM.from_pretrained('lora-fqa-merged'),但是不适合继续微调 LoRA（因为已经合并成普通权重）
 # 所以建议还是只保存LoRA 权重，不修改原模型
# model = model.merge_and_unload() 
# model.save_pretrained('lora-fqa-merged') 
'''

# 加载合并后的新模型
model = AutoModelForCausalLM.from_pretrained('lora-fqa')

# 加载tokenizer
tokenizer = AutoTokenizer.from_pretrained('lora-fqa')

question = '我想退货该怎么办？'
inputs = tokenizer(question, return_tensors='pt')
outputs = model.generate(**inputs)
text = tokenizer.decode(outputs[0],skip_special_tokens=True)
'''