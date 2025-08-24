import json
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts.prompt import PromptTemplate
from deepeval.models.base_model import DeepEvalBaseLLM
from pydantic import BaseModel

class AWSBedrock(DeepEvalBaseLLM):
    def __init__(self, model):
        self.model = model

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        parser = PydanticOutputParser(pydantic_object=schema)
        prompt_template = PromptTemplate(
            template = """
            Respond to the following prompt:

            {query}

            Your response must strictly adhere to this JSON format:
            {format_instructions}

            Ensure your response is a valid JSON object. Do not include any text outside the JSON structure.

            Response:
            """,
            input_variables=["query"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        formatted_prompt = prompt_template.format(query=prompt)
        response = self.model.invoke(formatted_prompt)

        if hasattr(response, 'content'):
            response_text = response.content
        else:
            response_text = str(response)

        try:
            json_result = json.loads(response_text)
            return schema(**json_result)
        except json.JSONDecodeError:
            try:
                json_start = response_text.index('{')
                json_end = response_text.rindex('}') + 1
                json_str = response_text[json_start:json_end]
                json_result = json.loads(json_str)
                return schema(**json_result)
            except (ValueError, json.JSONDecodeError):
                raise ValueError(f"Failed to parse valid JSON from the model response: {response_text}")

    async def a_generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        return self.generate(prompt, schema)

    def get_model_name(self):
        return "AWS Bedrock Claude 3 Haiku Model"