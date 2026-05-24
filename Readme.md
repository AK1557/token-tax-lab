# Token Tax Lab

This repository contains an experimental lab designed to measure and quantify the **"Token Tax"** (or token overhead) that occurs when interacting with LLM APIs. For this experimentation, we use the OpenAI API to observe these overheads, though similar overheads may exist with other API providers as well.

## Overview

When interacting with LLM APIs (like OpenAI), the actual billed tokens (e.g., `response.usage.total_tokens`) are typically higher than the raw token count of your text. This difference represents the overhead of internal formatting injected by the API provider, such as:
- Message framing (e.g., `<|im_start|>`, `<|im_end|>`)
- Role indicators (e.g., `user`, `system`, `assistant`)
- JSON schema structures for function calling/tools
- Reasoning tokens

By calculating the difference between the **manual token count** (the raw text tokens calculated locally) and the **actual billed API tokens**, this project evaluates this "Token Tax" to help developers understand the true token cost of complex API requests.

## Model Used for Testing

All experiments in this lab are currently configured to test against the **`gpt-5-mini`** model. The `tiktoken` library is used to generate the manual token counts to compare against the API usage.

## Experiments

The lab includes a progressive series of scripts to evaluate how the token tax scales with request complexity:

1. **`baseline.py`**
   - Measures the base token overhead for a simple user prompt.
   
2. **`enterprise-system-prompt.py`**
   - Measures the token tax introduced when a comprehensive enterprise system prompt is injected into the conversation.

3. **`mcp-tool-tax.py`**
   - Measures the token overhead introduced by function calling by providing a single tool schema (`weather_tool`).

4. **`mcp-multiple-tool-tax.py`**
   - Evaluates how the token tax scales when the model is provided with a large array of complex tools (weather, stock, email, calendar, and search).

## How to Run

1. Clone the repository and navigate to the project directory.
2. Activate your Python virtual environment (recommended).
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up your `.env` file with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```
5. Run any of the experiment scripts to view the token tax calculation in the terminal:
   ```bash
   python mcp-multiple-tool-tax.py
   ```
