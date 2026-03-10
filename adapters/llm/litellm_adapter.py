import json
from litellm import completion
from typing import Type, TypeVar
from pydantic import BaseModel
import os

from ports.llm_port import LLMPort

T = TypeVar('T', bound=BaseModel)

class LiteLLMAdapter(LLMPort):
    def __init__(self, model_name: str = None):
        self.model = model_name or os.getenv("LITELLM_MODEL", "gemini-3.1-pro")
        
    def generate_structured_output(self, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        vertex_location = os.getenv("VERTEX_LOCATION", "us-central1")
        if self.model.startswith("vertex_ai/") and vertex_location == "global":
            vertex_location = "us-central1"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        completion_kwargs = {
            "model": self.model,
            "messages": messages,
            "vertex_location": vertex_location,
        }

        # LiteLLM's Vertex provider rejects response_format=PydanticModel, so
        # enforce JSON via the prompt and parse the raw content ourselves.
        if self.model.startswith("vertex_ai/"):
            schema_prompt = (
                "\n\nReturn only valid JSON matching this schema exactly:\n"
                f"{json.dumps(response_model.model_json_schema(), indent=2)}"
            )
            completion_kwargs["messages"] = [
                {"role": "system", "content": system_prompt + schema_prompt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            completion_kwargs["response_format"] = response_model

        response = completion(**completion_kwargs)
        content = response.choices[0].message.content

        try:
            if isinstance(content, str):
                content = content.strip()
                if content.startswith("```"):
                    content = content.strip("`")
                    if content.startswith("json"):
                        content = content[4:].strip()
            parsed_data = json.loads(content)
            
            if isinstance(parsed_data, list) and len(parsed_data) > 0:
                parsed_data = parsed_data[0]
                
            return response_model(**parsed_data)
        except Exception as e:
            print(f"Error parsing LLM response: {e}")
            print(f"Raw Output: {content}")
            raise
