from __future__ import annotations
from dataclasses import dataclass, asdict
import math



@dataclass(frozen=True)
class UpperConfig:
    width: int = 256
    layers: int = 4
    heads: int = 8
    learning_rate: float = 1e-4
    epochs: int = 4
    micro_batch_size: int = 256
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.02
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.02  # None records KL without early stopping.
    minibatch_size: int = 0
    optimizer: str = 'inherit'
    value_learning_rate: float = 0.
    weight_decay: float = 0.
    adam_eps: float = 1e-8
    architecture: str = 'legacy'
    latents: int = 16
    critic_epochs: int = 4
    effective_batch_size: int = 6144
    critic_effective_batch_size: int = 0  # 0 inherits effective_batch_size for old checkpoints.
    critic_target: str = 'mc'
    measure_value_loss: bool = False

    def __post_init__(self):
        if (not all(math.isfinite(value) for key, value in asdict(self).items()
                    if key not in ('optimizer', 'target_kl', 'architecture', 'critic_target', 'measure_value_loss'))
                or min(self.width, self.layers, self.heads, self.epochs, self.micro_batch_size) < 1
                or self.width % self.heads or self.learning_rate <= 0
                or not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1
                or not 0 < self.clip < 1
                or (self.target_kl is not None and
                    (not math.isfinite(self.target_kl) or self.target_kl <= 0))
                or self.max_grad_norm <= 0 or min(self.entropy_coef, self.value_coef) < 0
                or type(self.minibatch_size) is not int or self.minibatch_size < 0
                or self.optimizer not in ('inherit', 'adamw') or self.adam_eps <= 0
                or min(self.weight_decay, self.value_learning_rate) < 0
                or (self.optimizer == 'inherit' and (self.weight_decay or self.value_learning_rate))):
            raise ValueError('invalid strategic PPO configuration')
        if self.architecture not in ('legacy', 'upper-latent-actions-v1'):
            raise ValueError('unknown upper architecture contract')
        if self.critic_target not in ('mc', 'frozen-lambda') or (
                self.architecture == 'legacy' and self.critic_target != 'mc'):
            raise ValueError('critic target override requires unified upper')
        if type(self.measure_value_loss) is not bool or (
                self.measure_value_loss and self.architecture == 'legacy'):
            raise ValueError('value loss measurement requires unified upper and a boolean option')
        if (type(self.critic_effective_batch_size) is not int or self.critic_effective_batch_size < 0
                or (self.architecture == 'legacy' and self.critic_effective_batch_size)):
            raise ValueError('critic effective batch requires unified upper and a nonnegative integer')
        if self.architecture != 'legacy' and (
                self.gamma != 1 or self.target_kl is not None or self.optimizer != 'adamw'
                or min(self.latents, self.critic_epochs, self.effective_batch_size) < 1):
            raise ValueError('unified upper requires complete-game gamma1, AdamW and monitor-only KL')
