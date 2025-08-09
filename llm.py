from openai import OpenAI
import os

client = OpenAI(api_key="your-api-key-here")

# A function
def token(messages, model, image_url):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error in API call: {e}")
        raise