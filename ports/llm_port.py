from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import Type, TypeVar

T = TypeVar('T', bound=BaseModel)

class LLMPort(ABC):
    @abstractmethod
    def generate_structured_output(self, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
        """Sends prompts to the LLM and guarantees the output matches the Pydantic model."""
        pass
