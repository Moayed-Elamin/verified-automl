from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-5",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": "In one sentence, what's the difference between model selection and hyperparameter tuning?",
        }
    ],
)

print(next(block.text for block in response.content if block.type == "text"))
