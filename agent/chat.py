import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

base_url = os.getenv("LITELLM_BASE_URL")
api_key = os.getenv("LITELLM_API_KEY")


MODEL = "openai/gpt-4o-mini"  # the model alias your LiteLLM proxy serves
MAX_MEMORY_LIMIT = 5

total_tokens = 0
prompt_tokens = 0
out_tokens = 0
memory_context = [{"role": "system", "content": "You are a helpful AI assistant."}]

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
)
print("LiteLLM client ready | base_url:", base_url, "| model:", MODEL)


def ask(messages_window, temperature=0.7, model=MODEL):
    r = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=messages_window,
    )
    return r.choices[0].message.content, (
        r.usage.prompt_tokens,
        r.usage.completion_tokens,
    )


print("Multi-turn Chat----------------------('exit' to quit)")
while True:
    temperature = float(input("Enter the required temperature :"))
    user = input("You: ")
    if user.lower() == "exit":
        break
    memory_context.append({"role": "user", "content": user})
    assistant, usage = ask(memory_context, temperature)

    print("You: ", user)
    print("Assistant: ", assistant)
    memory_context.append({"role": "assistant", "content": assistant})

    if len(memory_context) > MAX_MEMORY_LIMIT * 2:
        memory_context = memory_context[-MAX_MEMORY_LIMIT * 2:]
    (prompt, output) = usage
    prompt_tokens += prompt
    out_tokens += output
    print(
        f"USAGE (IN: {prompt_tokens} OUT: {out_tokens} TOTAL: {prompt_tokens + out_tokens} )"
    )
