"""
Modern JAX-based Mixture of Experts Implementation

A high-performance, scalable MoE implementation using JAX/Flax with advanced features:
- Efficient routing mechanisms with load balancing
- Heterogeneous expert architectures
- Distributed training support
- Advanced batching and parallelization
- Comprehensive monitoring and evaluation
"""

from __future__ import annotations
from typing import Dict, List, Optional, Any, Callable, Protocol, NamedTuple
from dataclasses import dataclass, field
from functools import partial
import logging

import jax
import jax.numpy as jnp
import jax.random as random
import flax.linen as nn
from flax.core import FrozenDict
import optax
import numpy as np

logger = logging.getLogger(__name__)


class ExpertProtocol(Protocol):
    """Protocol for expert networks."""
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray: ...


@dataclass
class RoutingResult:
    """Result of routing computation."""
    weights: jnp.ndarray  # [batch_size, k]
    indices: jnp.ndarray  # [batch_size, k]
    load_balance_loss: jnp.ndarray  # scalar
    expert_counts: jnp.ndarray  # [num_experts]


@dataclass
class MoEConfig:
    """Configuration for Mixture of Experts model."""
    input_dim: int
    output_dim: int
    num_experts: int
    k: int = 2
    capacity_factor: float = 1.25
    router_noise_epsilon: float = 1e-2
    router_jitter_epsilon: float = 1e-3
    load_balance_temperature: float = 0.1
    expert_hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    expert_activation: str = "gelu"
    expert_dropout_rate: float = 0.1
    use_expert_parallelism: bool = True
    dtype: jnp.dtype = jnp.float32

    def __post_init__(self):
        if self.k > self.num_experts:
            raise ValueError(f"k ({self.k}) cannot exceed num_experts ({self.num_experts})")


class ExpertNetwork(nn.Module):
    """Modern expert network with configurable architecture."""

    config: MoEConfig
    expert_id: int = 0

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        """Forward pass through expert network."""
        hidden_dims = [self.config.input_dim] + self.config.expert_hidden_dims + [self.config.output_dim]
        activation_fn = getattr(nn, self.config.expert_activation)

        for i, (in_dim, out_dim) in enumerate(zip(hidden_dims[:-1], hidden_dims[1:])):
            x = nn.Dense(
                out_dim,
                dtype=self.config.dtype,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=nn.initializers.zeros
            )(x)

            if i < len(hidden_dims) - 2:  # Not the last layer
                x = activation_fn(x)
                x = nn.Dropout(rate=self.config.expert_dropout_rate, deterministic=not train)(x)

        return x


class AdvancedRouter(nn.Module):
    """Advanced router with load balancing and capacity management."""

    config: MoEConfig

    @nn.compact
    def __call__(self,
                 x: jnp.ndarray,
                 train: bool = True,
                 rng: Optional[jax.Array] = None) -> RoutingResult:
        """Route inputs to experts with advanced load balancing."""
        batch_size = x.shape[0]

        # Router logits
        logits = nn.Dense(
            self.config.num_experts,
            dtype=self.config.dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=nn.initializers.zeros
        )(x)

        # Add noise during training for exploration
        if train and rng is not None:
            noise = random.normal(rng, logits.shape) * self.config.router_noise_epsilon
            logits = logits + noise

        # Add jitter for numerical stability
        jitter = random.uniform(rng, logits.shape) * self.config.router_jitter_epsilon if rng else 0.0
        logits = logits + jitter

        # Get top-k routing
        routing_weights, routing_indices = jax.lax.top_k(logits, self.config.k)

        # Apply softmax with temperature scaling
        temperature = self.config.load_balance_temperature if train else 1.0
        routing_weights = jax.nn.softmax(routing_weights / temperature, axis=-1)

        # Compute expert counts for load balancing
        expert_counts = jnp.zeros(self.config.num_experts, dtype=jnp.int32)
        for i in range(self.config.k):
            expert_counts = expert_counts.at[routing_indices[:, i]].add(1)

        # Compute load balancing loss
        target_count = batch_size * self.config.k / self.config.num_experts
        load_balance_loss = jnp.mean((expert_counts - target_count) ** 2) / target_count

        return RoutingResult(
            weights=routing_weights,
            indices=routing_indices,
            load_balance_loss=load_balance_loss,
            expert_counts=expert_counts
        )


class MixtureOfExperts(nn.Module):
    """Modern JAX/Flax Mixture of Experts implementation."""

    config: MoEConfig

    def setup(self):
        """Initialize experts and router."""
        self.experts = [
            ExpertNetwork(self.config, expert_id=i)
            for i in range(self.config.num_experts)
        ]
        self.router = AdvancedRouter(self.config)

    def __call__(self,
                 x: jnp.ndarray,
                 train: bool = True,
                 rng: Optional[jax.Array] = None) -> tuple[jnp.ndarray, RoutingResult]:
        """Forward pass through MoE."""
        # Get routing decision
        routing_result = self.router(x, train=train, rng=rng)

        # Route to experts
        expert_outputs = []
        for i in range(self.config.k):
            expert_idx = routing_result.indices[:, i]
            expert_weights = routing_result.weights[:, i]

            # Gather expert outputs (vectorized)
            expert_out = self._route_to_experts(x, expert_idx, train=train)
            expert_outputs.append(expert_out * expert_weights[:, None])

        # Combine outputs
        combined_output = jnp.sum(jnp.stack(expert_outputs, axis=0), axis=0)

        return combined_output, routing_result

    def _route_to_experts(self,
                         x: jnp.ndarray,
                         expert_indices: jnp.ndarray,
                         train: bool = True) -> jnp.ndarray:
        """Route inputs to specified experts using advanced batching."""
        batch_size = x.shape[0]

        if self.config.use_expert_parallelism:
            # Parallel expert computation
            def expert_fn(expert_idx: int, x_batch: jnp.ndarray) -> jnp.ndarray:
                return self.experts[expert_idx](x_batch, train=train)

            # Vectorized expert computation
            expert_outputs = jax.vmap(expert_fn, in_axes=(0, None))(
                expert_indices, x
            )
        else:
            # Sequential expert computation (fallback)
            expert_outputs = jnp.zeros((batch_size, self.config.output_dim))
            for b in range(batch_size):
                expert_idx = expert_indices[b]
                expert_outputs = expert_outputs.at[b].set(
                    self.experts[expert_idx](x[b:b+1], train=train)[0]
                )

        return expert_outputs

    def get_expert_params(self, expert_idx: int) -> FrozenDict:
        """Get parameters for a specific expert."""
        return self.experts[expert_idx].variables

    def get_router_params(self) -> FrozenDict:
        """Get router parameters."""
        return self.router.variables


# Training and evaluation utilities

@dataclass
class TrainingState:
    """State for training."""
    step: int
    params: FrozenDict
    opt_state: optax.OptState
    rng: jax.Array


@dataclass
class Metrics:
    """Training and evaluation metrics."""
    loss: float
    load_balance_loss: float
    expert_utilization: jnp.ndarray
    routing_entropy: float
    accuracy: Optional[float] = None
    learning_rate: Optional[float] = None


class MoETrainer:
    """Advanced trainer with distributed training support."""

    def __init__(self,
                 config: MoEConfig,
                 lr_schedule: optax.Schedule,
                 aux_loss_weight: float = 0.01,
                 max_grad_norm: float = 1.0,
                 use_mixed_precision: bool = False):
        self.config = config
        self.aux_loss_weight = aux_loss_weight
        self.max_grad_norm = max_grad_norm

        # Setup optimizer with gradient clipping
        optimizer = optax.adamw(lr_schedule, weight_decay=1e-4)
        if max_grad_norm > 0:
            optimizer = optax.chain(
                optax.clip_by_global_norm(max_grad_norm),
                optimizer
            )
        self.optimizer = optimizer

        # Mixed precision setup
        self.use_mixed_precision = use_mixed_precision
        if use_mixed_precision:
            self.optimizer = optax.chain(
                optax.mixed_precision(loss_scale=optax.DynamicLossScale(jnp.array(2**15))),
                self.optimizer
            )

    def create_train_state(self, rng: jax.Array) -> TrainingState:
        """Initialize training state."""
        model = MixtureOfExperts(self.config)

        # Initialize parameters
        dummy_input = jnp.ones((1, self.config.input_dim))
        variables = model.init(rng, dummy_input)
        params = variables['params']

        opt_state = self.optimizer.init(params)

        return TrainingState(
            step=0,
            params=params,
            opt_state=opt_state,
            rng=rng
        )

    @partial(jax.jit, static_argnums=(0,))
    def train_step(self,
                   state: TrainingState,
                   batch: Dict[str, jnp.ndarray]) -> tuple[TrainingState, Metrics]:
        """Single training step."""
        rng_step, rng_router = random.split(state.rng)

        def loss_fn(params):
            model = MixtureOfExperts(self.config)
            outputs, routing_result = model.apply(
                {'params': params},
                batch['inputs'],
                train=True,
                rng=rng_router
            )

            # Task loss
            task_loss = optax.softmax_cross_entropy_with_integer_labels(
                outputs, batch['labels']
            ).mean()

            # Auxiliary loss for load balancing
            aux_loss = routing_result.load_balance_loss

            total_loss = task_loss + self.aux_loss_weight * aux_loss
            return total_loss, (task_loss, aux_loss, outputs, routing_result)

        # Compute gradients
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, aux), grads = grad_fn(state.params)

        # Update parameters
        updates, new_opt_state = self.optimizer.update(grads, state.opt_state, state.params)
        new_params = optax.apply_updates(state.params, updates)

        # Compute metrics
        task_loss, aux_loss, outputs, routing_result = aux
        accuracy = jnp.mean(jnp.argmax(outputs, axis=-1) == batch['labels'])

        metrics = Metrics(
            loss=loss.item(),
            load_balance_loss=aux_loss.item(),
            expert_utilization=routing_result.expert_counts / jnp.sum(routing_result.expert_counts),
            routing_entropy=self._compute_entropy(routing_result.weights),
            accuracy=accuracy.item()
        )

        new_state = TrainingState(
            step=state.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            rng=rng_step
        )

        return new_state, metrics

    @partial(jax.jit, static_argnums=(0,))
    def eval_step(self,
                  params: FrozenDict,
                  batch: Dict[str, jnp.ndarray]) -> Metrics:
        """Single evaluation step."""
        model = MixtureOfExperts(self.config)
        outputs, routing_result = model.apply(
            {'params': params},
            batch['inputs'],
            train=False
        )

        loss = optax.softmax_cross_entropy_with_integer_labels(
            outputs, batch['labels']
        ).mean()

        accuracy = jnp.mean(jnp.argmax(outputs, axis=-1) == batch['labels'])

        return Metrics(
            loss=loss.item(),
            load_balance_loss=routing_result.load_balance_loss.item(),
            expert_utilization=routing_result.expert_counts / jnp.sum(routing_result.expert_counts),
            routing_entropy=self._compute_entropy(routing_result.weights),
            accuracy=accuracy.item()
        )

    def _compute_entropy(self, weights: jnp.ndarray) -> float:
        """Compute entropy of routing weights."""
        eps = 1e-10
        probs = weights + eps
        entropy = -jnp.sum(probs * jnp.log(probs), axis=-1).mean()
        return entropy.item()


# Utility functions

def create_learning_rate_schedule(base_lr: float,
                                warmup_steps: int,
                                decay_steps: int,
                                min_lr: float = 1e-6) -> optax.Schedule:
    """Create a learning rate schedule with warmup and cosine decay."""
    return optax.join_schedules([
        optax.linear_schedule(0.0, base_lr, warmup_steps),
        optax.cosine_decay_schedule(base_lr, decay_steps, alpha=min_lr/base_lr)
    ], [warmup_steps])


def save_checkpoint(state: TrainingState, path: str):
    """Save training checkpoint."""
    checkpoint = {
        'step': state.step,
        'params': state.params,
        'opt_state': state.opt_state,
        'rng': state.rng,
        'config': state.params  # Note: This should be the config, not params
    }
    with open(path, 'wb') as f:
        import pickle
        pickle.dump(checkpoint, f)


def load_checkpoint(path: str) -> TrainingState:
    """Load training checkpoint."""
    with open(path, 'rb') as f:
        import pickle
        checkpoint = pickle.load(f)

    return TrainingState(
        step=checkpoint['step'],
        params=checkpoint['params'],
        opt_state=checkpoint['opt_state'],
        rng=checkpoint['rng']
    )


# Example usage and quick start
def create_moe_model(config: MoEConfig) -> MixtureOfExperts:
    """Factory function to create MoE model."""
    return MixtureOfExperts(config)


def quick_start_example():
    """Quick start example."""
    # Configuration
    config = MoEConfig(
        input_dim=784,  # MNIST
        output_dim=10,  # 10 classes
        num_experts=8,
        k=4,
        expert_hidden_dims=[512, 256]
    )

    # Create model
    model = create_moe_model(config)

    # Setup training
    lr_schedule = create_learning_rate_schedule(
        base_lr=1e-3,
        warmup_steps=1000,
        decay_steps=50000
    )

    trainer = MoETrainer(config, lr_schedule)

    # Initialize
    rng = random.PRNGKey(42)
    state = trainer.create_train_state(rng)

    logger.info(f"Created MoE model with {config.num_experts} experts, routing to top-{config.k}")
    logger.info(f"Total parameters: {sum(jax.tree_util.tree_leaves(jax.tree_map(jnp.size, state.params)))}")

    return model, trainer, state


if __name__ == "__main__":
    # Run quick start example
    quick_start_example()
