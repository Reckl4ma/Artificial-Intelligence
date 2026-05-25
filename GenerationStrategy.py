from abc import ABC, abstractmethod
import torch


class GenerationStrategy(ABC):
    @abstractmethod
    def select_token(self, probabilities):
        pass

    @abstractmethod
    def get_name(self):
        pass


class SamplingStrategy(GenerationStrategy):
    def select_token(self, probabilities):
        return torch.multinomial(probabilities, num_samples=1).item()

    def get_name(self):
        return "sampling"


class GreedyStrategy(GenerationStrategy):
    def select_token(self, probabilities):
        return int(torch.argmax(probabilities).item())

    def get_name(self):
        return "greedy"