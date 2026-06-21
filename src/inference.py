"""
Generate SQL from a question using the fine-tuned Gemma 3 + LoRA adapter.

Run on a GPU machine after training:
    python inference.py "How many corporate customers are there?"
"""
from __future__ import annotations

import os
import sys

MAX_SEQ_LEN = 2048
ADAPTER = os.environ.get(
    "ADAPTER_DIR",
    os.path.join(os.path.dirname(__file__), "..", "outputs",
                 "gemma3-4b-text2sql-lora"),
)


def load_model(adapter_dir: str = ADAPTER):
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastModel.from_pretrained(
        model_name=adapter_dir,          # loads base + the saved LoRA adapter
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
    FastModel.for_inference(model)
    return model, tokenizer


def generate_sql(model, tokenizer, schema: str, question: str) -> str:
    from prompt import clean_sql, to_messages

    messages = to_messages(schema, question)
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(input_ids=inputs, max_new_tokens=128,
                         temperature=0.0, do_sample=False)
    text = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
    return clean_sql(text)


if __name__ == "__main__":
    from schema import SCHEMA_DDL

    question = " ".join(sys.argv[1:]) or "How many corporate customers are there?"
    model, tokenizer = load_model()
    sql = generate_sql(model, tokenizer, SCHEMA_DDL, question)
    print("Question:", question)
    print("SQL     :", sql)
