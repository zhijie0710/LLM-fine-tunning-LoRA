# LoRA Fine-Tune Demo: FAQ Customer Support

This is a **small-scale demo project** for fine-tuning **GPT-2** using **LoRA (Low-Rank Adaptation)**.  
The task is **customer support question-answering**, i.e., given a user question, the model generates a short, relevant answer.  

Designed to run on a **MacBook CPU environment**, no GPU required.

---

## Task Description

**Objective:** Fine-tune a pre-trained causal language model (GPT-2) to answer customer support questions from a small FAQ dataset.

- **Input:** Customer question (e.g., `"How can I contact support?"`)  
- **Output:** Short answer from the FAQ dataset (e.g., `"Please visit our Support page."`)  
- **Dataset:** Small JSON FAQ data (`faq_data.json`)  
- **Goal:** Model learns to generate **one accurate answer per question**.

This is a **lightweight demo**, suitable for prototyping customer support automation or learning LoRA fine-tuning techniques.

---

## Project Structure

```python
fine_tune/
│
├── lora.py # LoRA fine-tuning script
├── inference.py # Demo inference script
├── faq_data.json # Small FAQ dataset
├── requirements.txt # Python dependencies
├── .gitignore # Ignore venv and cache files
└── README.md
```
## Features

- Fine-tune GPT-2 for **customer support Q&A** using **PEFT LoRA**  
- Small FAQ dataset for **fast CPU training**  
- Easy inference to get answers to questions  
- Lightweight setup for **demo / prototype**  

---

## Requirements

```bash
Python 3.11+
```

## Install dependencies:

```python
pip install -r requirements.txt
```

## Quick Start: Run Demo

Follow these steps to quickly train and test the model:
```
# 1. Clone the repository
git clone git@github.com:zhijie0710/fine-tune-demo.git
cd fine-tune-demo

# 2. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Fine-tune the model on the small FAQ dataset
python lora.py

# 5. Test the model with a demo question
python inference.py
```
# Example Output:

```
Question: How can I contact support?
Answer: Please visit our Support page.
```

## Notes

CPU-only environment, Mac M1/M2/M3 compatible with PyTorch MPS if available

For larger datasets or GPU training, adjust TrainingArguments in lora.py

## License

This project is for demo / learning purposes. Free to use for experimentation.