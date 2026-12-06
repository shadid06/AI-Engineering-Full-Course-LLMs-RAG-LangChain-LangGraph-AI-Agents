import dotenv
import os
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionSystemMessageParam

from transformers import AutoTokenizer, PreTrainedTokenizerBase

dotenv.load_dotenv()

# GROQ_API_KEY
# HF_TOKEN


class ChatBot:
    def __init__(self) -> None:
        api_key: str | None = os.getenv('GROQ_API_KEY')
        self.llm: OpenAI = OpenAI(
            api_key=api_key,
            base_url='https://api.groq.com/openai/v1'
        )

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

        self.iteration: int = 0

    def trim_message(self, max_number: int = 6) -> None:
        system_messages: list[ChatCompletionMessageParam] = [
            m for m in self.messages if m['role'] == 'system']
        other_messages: list[ChatCompletionMessageParam] = [
            m for m in self.messages if m['role'] != 'system']

        if len(other_messages) <= max_number:
            return

        trimmed_messages: list[ChatCompletionMessageParam] = other_messages[-max_number:]
        self.messages = system_messages + trimmed_messages

    def summarize_messages(self, every: int = 5, keep_last: int = 4) -> None:
        # Run only after every `every` turns.
        if self.iteration % every != 0:
            return

        system_prompt: ChatCompletionMessageParam = self.messages[0]
        old_messages: list[ChatCompletionMessageParam] = self.messages[1:-keep_last]
        recent_messages: list[ChatCompletionMessageParam] = self.messages[-keep_last:]

        if not old_messages:
            return

        # Send old messages as plain text so the model summarizes them
        # instead of replying to the last question.
        transcript: str = '\n'.join(
            f"{m['role']}: {m.get('content', '')}" for m in old_messages)

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    'role': 'system',
                    'content': 'Summarize this conversation concisely, keeping facts and decisions.'
                },
                {'role': 'user', 'content': transcript},
            ]
        )

        if response.usage:
            self.total_tokens += response.usage.total_tokens
            self.input_token += response.usage.prompt_tokens
            self.output_token += response.usage.completion_tokens

        summary: str = response.choices[0].message.content or ''
        summary_message: ChatCompletionSystemMessageParam = {
            'role': 'system',
            'content': f'Summary of the earlier conversation:\n{summary}'
        }
        self.messages = [system_prompt, summary_message, *recent_messages]

    def bot(self, message: str) -> str:
        self.messages.append(
            {
                "role": "user", 'content': message
            }
        )
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',

            messages=self.messages,
            stream=True,
            stream_options={'include_usage': True}
        )

        response_text: str = ""

        for chunk in response:
            if chunk.choices:
                delta: str | None = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_token += chunk.usage.prompt_tokens
                self.output_token += chunk.usage.completion_tokens

        self.messages.append(
            {
                "role": "assistant", 'content': response_text
            }
        )

        self.iteration += 1
        # self.trim_message()
        self.summarize_messages()

        # if len(self.messages) > 1 + self.MAX_HISTORY_MESSAGES:
        #     # Keep the system prompt at index 0 and only the latest 5 conversation turns.
        #     del self.messages[1:-self.MAX_HISTORY_MESSAGES]

        return response_text

    def chat(self) -> None:
        tokenizer: PreTrainedTokenizerBase | None = AutoTokenizer.from_pretrained(
            'unsloth/Meta-Llama-3.1-8B')
        if tokenizer is None:
            raise RuntimeError('Tokenizer load failed')
        while True:
            user_input: str = input(
                'ask something or press q to terminate: ').strip()

            if user_input.lower() == 'q':
                print('Good Luck')
                break

            if not user_input:
                continue
            token_count: int = len(tokenizer.encode(user_input))
            print(f'tokens {token_count}')
            if token_count > 20:
                print('limit exceeded, try something else')
                continue
            if self.total_tokens > 20000:
                print('Daily token limit exceeded. Ask something tomorrow.')
                break
            self.bot(user_input)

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
