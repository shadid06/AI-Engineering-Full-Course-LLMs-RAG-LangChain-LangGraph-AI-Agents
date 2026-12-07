import dotenv
import os
from openai import OpenAI

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionSystemMessageParam

from transformers import AutoTokenizer, PreTrainedTokenizerBase

dotenv.load_dotenv()


class Analyzer:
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
                Classify the senitement of the text as positive, negative, neutral
                '''
            },
            {
                'role': 'user',
                'content': 'I absolutely loved this product'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: positive'
            },
            {
                'role': 'user',
                'content': 'The time was way too long'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: negative'
            },
            {
                'role': 'user',
                'content': 'nothing special about this'
            },
            {
                'role': 'assistant',
                'content': 'sentiment: neutral'
            },
        ]
        # self.total_tokens: int = 0
        # self.input_token: int = 0
        # self.output_token: int = 0

        # self.iteration: int = 0

    def sentiment_analysis(self, text):

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            temperature=0.1,
            messages=[

                *self.messages,
                {'role': 'user', 'content': text}
            ]
        )

        return response.choices[0].message.content


def main():
    analyzer = Analyzer()

    response = analyzer.sentiment_analysis("I love this product")

    print(response)


if __name__ == '__main__':
    main()
