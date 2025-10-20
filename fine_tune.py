
import os
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset

def fine_tune_model():
    # Load the dataset
    dataset = load_dataset('json', data_files='dataset.jsonl')

    # Load the tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained('distilgpt2')
    model = AutoModelForCausalLM.from_pretrained('distilgpt2')

    # Add a padding token to the tokenizer
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))

    # Tokenize the dataset
    def tokenize_function(examples):
        outputs = tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)
        outputs["labels"] = outputs["input_ids"][:]
        return outputs

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Set up training arguments
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=1,
        per_device_train_batch_size=2,
        save_steps=10_000,
        save_total_limit=2,
        logging_dir='./logs',
    )

    # Create the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
    )

    # Fine-tune the model
    trainer.train()

    # Save the fine-tuned model
    model.save_pretrained('./fine-tuned-model')
    tokenizer.save_pretrained('./fine-tuned-model')

if __name__ == "__main__":
    fine_tune_model()
