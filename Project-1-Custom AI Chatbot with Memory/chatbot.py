"""
-------------------------------------------------------------
Project: Custom AI Chatbot with Memory
Organization: DecodeLabs - Generative AI Industrial Training Kit

Description:
A terminal-based AI chatbot that maintains conversation history
during a live session using OpenRouter's OpenAI-compatible API.

Features:
- Connects to an AI language model
- Maintains conversation history in memory
- Preserves context throughout the session
- Validates user input
- Uses a sliding window to prevent excessive context growth
- Handles API errors gracefully
-------------------------------------------------------------
"""

import os
import sys
from openai import OpenAI

# ==========================================================
# Configuration
# ==========================================================

MODEL = "openai/gpt-oss-20b:free"
MAX_TURNS = 20
SYSTEM_PROMPT = "You are a helpful, friendly assistant."

# ==========================================================
# Initialize OpenRouter Client
# ==========================================================

api_key = os.environ.get("OPENROUTER_API_KEY")

if not api_key:
    print("ERROR: OPENROUTER_API_KEY is not set.")
    print()
    print("Windows PowerShell:")
    print('$env:OPENROUTER_API_KEY="your-openrouter-api-key"')
    print()
    sys.exit(1)

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

# ==========================================================
# Conversation Memory
# ==========================================================

conversation_history = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]


# ==========================================================
# Helper Functions
# ==========================================================

def apply_sliding_window(history, max_turns=MAX_TURNS):
    """
    Keeps only the most recent conversation turns to prevent
    unlimited context growth.
    """

    system_message = history[0]
    messages = history[1:]

    max_messages = max_turns * 2

    if len(messages) > max_messages:
        messages = messages[-max_messages:]

    return [system_message] + messages


def get_model_response(history):
    """
    Sends the complete conversation history to the model
    and returns the assistant's response.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=history
    )

    return response.choices[0].message.content


# ==========================================================
# Main Application
# ==========================================================

def main():

    print("=" * 60)
    print("      Custom AI Chatbot with Memory")
    print("             Powered by OpenRouter")
    print("=" * 60)

    print("Type your message and press Enter.")
    print("Type 'exit' or 'quit' to end the session.\n")

    while True:

        user_input = input("You: ").strip()

        # Validate input
        if not user_input:
            print("Please enter a non-empty message.\n")
            continue

        # Exit application
        if user_input.lower() in ("exit", "quit"):
            print("\nSession ended. Goodbye!")
            break

        # Store user message
        conversation_history.append(
            {
                "role": "user",
                "content": user_input
            }
        )

        try:

            reply = get_model_response(conversation_history)

        except Exception as e:

            print(f"\nAPI Error: {e}\n")

            # Remove failed user message
            conversation_history.pop()

            continue

        # Store assistant response
        conversation_history.append(
            {
                "role": "assistant",
                "content": reply
            }
        )

        # Keep conversation within memory limit
        conversation_history[:] = apply_sliding_window(
            conversation_history
        )

        print(f"\nAssistant: {reply}\n")


# ==========================================================
# Program Entry Point
# ==========================================================

if __name__ == "__main__":
    main()