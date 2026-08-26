from abc import ABC, abstractmethod
from typing import Generic, TypeVar

InputType = TypeVar("InputType")
OutputType = TypeVar("OutputType")


class BasePredictor(ABC, Generic[InputType, OutputType]):
    @abstractmethod
    def predict(self, input_data: InputType) -> OutputType:
        raise NotImplementedError("No implementation in abstract base class")
