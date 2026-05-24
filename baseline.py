from openai import OpenAI
from dotenv import load_dotenv
import os
import tiktoken

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = "gpt-5-mini"

# -----------------------------------------
# USER PROMPT
# -----------------------------------------

user_prompt = "What is Snowflake Cortex?"

# -----------------------------------------
# TOKENIZER
# -----------------------------------------

encoding = tiktoken.encoding_for_model(MODEL)

manual_input_tokens = len(
    encoding.encode(user_prompt)
)

# -----------------------------------------
# API CALL
# -----------------------------------------

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": user_prompt
        }
    ]
)

answer = response.choices[0].message.content

manual_output_tokens = len(
    encoding.encode(answer)
)

manual_total = (
    manual_input_tokens +
    manual_output_tokens
)

# -----------------------------------------
# OPENAI USAGE
# -----------------------------------------

usage = response.usage

api_prompt_tokens = usage.prompt_tokens
api_completion_tokens = usage.completion_tokens
api_total_tokens = usage.total_tokens

# reasoning tokens
reasoning_tokens = (
    usage.completion_tokens_details.reasoning_tokens
)

# -----------------------------------------
# TOKEN TAX CALCULATION
# -----------------------------------------

hidden_tax = (
    api_total_tokens -
    manual_total
)

tax_percentage = (
    hidden_tax / api_total_tokens
) * 100

# -----------------------------------------
# RESULTS
# -----------------------------------------

print("\n==============================")
print("TOKEN EXPERIMENT RESULTS")
print("==============================")

print(f"\nMODEL: {MODEL}")

print("\n--- MANUAL COUNT ---")
print(f"Input Tokens: {manual_input_tokens}")
print(f"Output Tokens: {manual_output_tokens}")
print(f"Manual Total: {manual_total}")

print("\n--- OPENAI API COUNT ---")
print(f"Prompt Tokens: {api_prompt_tokens}")
print(f"Completion Tokens: {api_completion_tokens}")
print(f"API Total Tokens: {api_total_tokens}")

print("\n--- REASONING TOKENS ---")
print(f"Reasoning Tokens: {reasoning_tokens}")

print("\n--- TOKEN TAX ---")
print(f"Hidden Token Tax: {hidden_tax}")
print(f"Tax Percentage: {tax_percentage:.2f}%")

print("\n==============================")