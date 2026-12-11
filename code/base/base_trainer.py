from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    @abstractmethod
    def run(self):
        """Run or resume the task described by the configuration."""
