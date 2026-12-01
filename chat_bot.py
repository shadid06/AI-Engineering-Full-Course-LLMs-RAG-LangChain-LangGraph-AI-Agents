import dotenv
import os
from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
import tiktoken

dotenv.load_dotenv()


class ChatBot:
    def __init__(self) -> None:
        api_key: str | None = os.getenv('GROQ_API_KEY')
        self.llm: OpenAI = OpenAI(
            api_key=api_key,
            base_url='https://api.groq.com/openai/v1'
        )
        self.MAX_HISTORY_TURNS: int = 5
        self.MAX_HISTORY_MESSAGES: int = self.MAX_HISTORY_TURNS * 2
        self.messages: list[ChatCompletionMessageParam] = [
            {
                'role': "system",
                'content': '''
                You are a helpful assistant and your name is shamim.
                Answer briefly and in a human-like manner. give short and helpful answer
                '''
            }
        ]
        self.total_tokens: int = 0
        self.input_token: int = 0
        self.output_token: int = 0

    def bot(self, message: str) -> str:
        self.messages.append(
            {
                "role": "user", 'content': message
            }
        )
        response: ChatCompletion = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b', messages=self.messages)

        response_text: str = response.choices[0].message.content or ""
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
            self.input_token += response.usage.prompt_tokens
            self.output_token += response.usage.completion_tokens
        return response_text

    def chat(self) -> None:
        encoding: tiktoken.Encoding = tiktoken.get_encoding('cl100k_base')
        while True:
            user_input: str = input(
                'ask something or press q to terminate: ').strip()

            if user_input.lower() == 'q':
                print('Good Luck')
                break

            if not user_input:
                continue
            token_count: int = len(encoding.encode(user_input))
            print(f'tokens {token_count}')
            if token_count > 200:
                print('limit exceeded, try something else')
                continue
            bot_answer: str = self.bot(user_input)
            print(bot_answer)

    def report(self) -> None:
        message: ChatCompletionMessageParam
        for message in self.messages:
            print(message)

        print(f'Consumed tokens: {self.total_tokens}')
        print(f'Input tokens: {self.input_token}')
        print(f'Output tokens: {self.output_token}')
        print(
            f'total_cost_in_million: {((self.input_token * 0.03) + (self.output_token * 0.03))/1000000}')


def main() -> None:
    chatbot: ChatBot = ChatBot()
    chatbot.chat()
    chatbot.report()


if __name__ == '__main__':
    main()
