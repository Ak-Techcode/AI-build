
from transformers import AutoModelForCausalLM, AutoTokenizer

def run_agent():
    # Load the fine-tuned model and tokenizer
    model_path = './fine-tuned-model'
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Define the instruction and user prompt
    instruction = "You are a helpful assistant. Your job is to answer the user's question."
    user_prompt = "What is the capital of France?"

    # Format the prompt
    prompt = f"### Instruction: {instruction} ### User: {user_prompt} ### Assistant:"

    # Set pad_token_id
    tokenizer.pad_token_id = tokenizer.eos_token_id

    # Encode the prompt and generate a response
    inputs = tokenizer(prompt, return_tensors='pt')
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_length=150,
        num_return_sequences=1,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Print the response
    print(response)

if __name__ == "__main__":
    run_agent()
