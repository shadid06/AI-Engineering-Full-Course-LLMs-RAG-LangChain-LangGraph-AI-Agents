import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()
os.getenv('GROQ_API_KEY')
print(os.getenv('GROQ_API_KEY'))

llm = OpenAI(
    api_key=os.getenv('GROQ_API_KEY'),
    base_url='https://api.groq.com/openai/v1'
)

MAX_HISTORY_TURNS = 5
MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2

messages = [
    {
        'role': "system",
        'content': '''
        You are a helpful assistant and your name is shamim.
        Answer briefly and in a human-like manner. give short and helpful answer
        '''
    }
]

# [
#         {"role": "user", 'content': message}
#     ]


def bot(message):
    messages.append(
        {
            "role": "user", 'content': message
        }
    )
    response = llm.chat.completions.create(
        model='openai/gpt-oss-20b', messages=messages)

    response_text = response.choices[0].message.content or ""
    messages.append(
        {
            "role": "assistant", 'content': response_text
        }
    )
    if len(messages) > 1 + MAX_HISTORY_MESSAGES:
        # Keep the system prompt at index 0 and only the latest 5 conversation turns.
        del messages[1:-MAX_HISTORY_MESSAGES]
    return response_text


def chat():
    while True:
        user_input = input(
            'ask something or press q to terminate: ').strip().lower()

        if (user_input == 'q'):
            print('Good Luck')
            break

        bot_answer = bot(user_input)
        print(bot_answer)


def main():
    chat()


if __name__ == '__main__':
    main()
