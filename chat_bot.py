import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )
        self.MAX_HISTORY_TURNS = 5
        self.MAX_HISTORY_MESSAGES = self.MAX_HISTORY_TURNS * 2
        self.messages = [
            {
                'role': "system",
                'content': '''
                You are a helpful assistant and your name is shamim.
                Answer briefly and in a human-like manner. give short and helpful answer
                '''
            }
        ]
        self.total_tokens = 0

    def bot(self, message):
        self.messages.append(
            {
                "role": "user", 'content': message
            }
        )
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b', messages=self.messages)

        response_text = response.choices[0].message.content or ""
        self.messages.append(
            {
                "role": "assistant", 'content': response_text
            }
        )

        if len(self.messages) > 1 + self.MAX_HISTORY_MESSAGES:
            # Keep the system prompt at index 0 and only the latest 5 conversation turns.
            del self.messages[1:-self.MAX_HISTORY_MESSAGES]

        if response.usage:
            self.total_tokens += response.usage.total_tokens

        return response_text

    def chat(self):
        while True:
            user_input = input(
                'ask something or press q to terminate: ').strip()

            if user_input.lower() == 'q':
                print('Good Luck')
                break

            if not user_input:
                continue

            bot_answer = self.bot(user_input)
            print(bot_answer)


def main():
    chatbot = ChatBot()
    chatbot.chat()
    print(f'Consumed tokens: {chatbot.total_tokens}')


if __name__ == '__main__':
    main()
