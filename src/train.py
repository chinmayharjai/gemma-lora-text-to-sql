"""
QLoRA fine-tuning of Gemma 3 4B for banking Text-to-SQL.

Designed to run on a single Colab GPU (free T4 works). Uses Unsloth for fast,
low-VRAM 4-bit QLoRA training. The same logic is mirrored in the Colab notebook
(notebooks/gemma_lora_finetune.ipynb), which is the recommended way to run this.

Run (on a GPU machine):
    python train.py
Outputs the trained LoRA adapter to ./outputs/gemma3-4b-text2sql-lora
"""
from __future__ import annotations

import json
import os

MODEL_NAME = os.environ.get("BASE_MODEL", "unsloth/gemma-3-4b-it")
MAX_SEQ_LEN = 2048
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs",
                       "gemma3-4b-text2sql-lora")


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    from prompt import to_messages

    # 1) Load Gemma 3 4B in 4-bit (QLoRA base)
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,          # 4-bit quantization -> fits a T4
        full_finetuning=False,
    )

    # 2) Attach LoRA adapters (only these train; base stays frozen)
    model = FastModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",   # save VRAM
        random_state=42,
    )

    # 3) Apply the Gemma-3 chat template and format examples to a single `text`
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
    here = os.path.dirname(__file__)
    data_dir = os.path.join(here, "..", "data")
    train_rows = load_jsonl(os.path.join(data_dir, "train.jsonl"))

    def format_example(r):
        messages = to_messages(r["schema"], r["question"]) + [
            {"role": "assistant", "content": r["sql"]},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    train_ds = Dataset.from_list([format_example(r) for r in train_rows])

    # 4) Supervised fine-tuning
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LEN,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,    # effective batch size 8
            warmup_steps=10,
            num_train_epochs=2,               # small dataset -> a couple of epochs
            learning_rate=2e-4,
            fp16=True,                        # T4 has no bf16
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=OUT_DIR,
            report_to="none",
        ),
    )

    # 5) Train only on the assistant's SQL (mask the prompt) for cleaner learning
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
    )

    trainer.train()

    # 6) Save the LoRA adapter (small; the base model is not duplicated)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("Saved LoRA adapter ->", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
