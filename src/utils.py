"""
Utility functions for MoE training, evaluation, and data handling.

This module provides comprehensive utilities for:
- Data loading and preprocessing
- Advanced metrics computation
- Visualization and monitoring
- Configuration management
- Experiment tracking
"""

from __future__ import annotations
from typing import Dict, List, Optional, Any, Callable, Tuple, Iterator
from dataclasses import dataclass, field
from pathlib import Path
import logging
import json
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from omegaconf import DictConfig, OmegaConf
import wandb
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.logging import RichHandler

from .moe import MoEConfig, Metrics, TrainingState, MixtureOfExperts

logger = logging.getLogger(__name__)
console = Console()


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for MoE models."""
    accuracy: float
    loss: float
    expert_utilization: jnp.ndarray
    routing_entropy: float
    load_balance_loss: float
    expert_specialization: jnp.ndarray  # How specialized each expert is
    routing_consistency: float  # How consistent routing decisions are
    capacity_efficiency: float  # How efficiently capacity is used
    per_class_accuracy: Optional[jnp.ndarray] = None
    confusion_matrix: Optional[jnp.ndarray] = None


class MoEEvaluator:
    """Advanced evaluator for MoE models with comprehensive metrics."""

    def __init__(self, config: MoEConfig, num_classes: Optional[int] = None):
        self.config = config
        self.num_classes = num_classes

    def evaluate(self,
                params: Any,
                test_data: Iterator[Tuple[jnp.ndarray, jnp.ndarray]],
                model: MixtureOfExperts,
                num_batches: Optional[int] = None) -> EvaluationMetrics:
        """Comprehensive evaluation of MoE model."""
        all_predictions = []
        all_labels = []
        all_routing_results = []
        total_loss = 0.0
        total_samples = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            eval_task = progress.add_task("Evaluating model...", total=num_batches)

            for batch_idx, (inputs, labels) in enumerate(test_data):
                if num_batches and batch_idx >= num_batches:
                    break

                # Forward pass
                outputs, routing_result = model.apply(
                    {'params': params},
                    inputs,
                    train=False
                )

                # Compute loss
                loss = jax.nn.softmax_cross_entropy_with_integer_labels(outputs, labels).mean()
                batch_size = inputs.shape[0]
                total_loss += loss * batch_size
                total_samples += batch_size

                # Store predictions and routing results
                predictions = jnp.argmax(outputs, axis=-1)
                all_predictions.append(predictions)
                all_labels.append(labels)
                all_routing_results.append(routing_result)

                progress.update(eval_task, advance=1)

        # Concatenate results
        all_predictions = jnp.concatenate(all_predictions)
        all_labels = jnp.concatenate(all_labels)

        # Compute basic metrics
        accuracy = jnp.mean(all_predictions == all_labels)
        avg_loss = total_loss / total_samples

        # Compute expert utilization
        expert_counts = jnp.sum(jnp.array([r.expert_counts for r in all_routing_results]), axis=0)
        expert_utilization = expert_counts / jnp.sum(expert_counts)

        # Compute routing entropy
        routing_entropies = jnp.array([self._compute_entropy(r.weights) for r in all_routing_results])
        avg_routing_entropy = jnp.mean(routing_entropies)

        # Compute load balancing loss
        load_balance_losses = jnp.array([r.load_balance_loss for r in all_routing_results])
        avg_load_balance_loss = jnp.mean(load_balance_losses)

        # Compute expert specialization
        expert_specialization = self._compute_expert_specialization(all_routing_results, all_labels)

        # Compute routing consistency
        routing_consistency = self._compute_routing_consistency(all_routing_results)

        # Compute capacity efficiency
        capacity_efficiency = self._compute_capacity_efficiency(expert_counts)

        # Per-class accuracy and confusion matrix
        per_class_accuracy = None
        confusion_mat = None
        if self.num_classes:
            per_class_accuracy = jnp.array([
                jnp.mean((all_predictions == all_labels) & (all_labels == c))
                for c in range(self.num_classes)
            ])
            confusion_mat = confusion_matrix(
                np.array(all_labels), np.array(all_predictions),
                labels=list(range(self.num_classes))
            )

        return EvaluationMetrics(
            accuracy=accuracy.item(),
            loss=avg_loss.item(),
            expert_utilization=expert_utilization,
            routing_entropy=avg_routing_entropy.item(),
            load_balance_loss=avg_load_balance_loss.item(),
            expert_specialization=expert_specialization,
            routing_consistency=routing_consistency,
            capacity_efficiency=capacity_efficiency,
            per_class_accuracy=per_class_accuracy,
            confusion_matrix=confusion_mat
        )

    def _compute_entropy(self, weights: jnp.ndarray) -> float:
        """Compute entropy of routing weights."""
        eps = 1e-10
        probs = weights + eps
        return -jnp.sum(probs * jnp.log(probs), axis=-1).mean().item()

    def _compute_expert_specialization(self,
                                     routing_results: List[Any],
                                     labels: jnp.ndarray) -> jnp.ndarray:
        """Compute how specialized each expert is for different classes."""
        num_experts = self.config.num_experts
        specialization_scores = jnp.zeros(num_experts)

        # For each expert, compute the entropy of class distribution it handles
        for expert_idx in range(num_experts):
            expert_labels = []
            for batch_idx, routing_result in enumerate(routing_results):
                batch_labels = labels[batch_idx * routing_result.indices.shape[0]:
                                     (batch_idx + 1) * routing_result.indices.shape[0]]
                for sample_idx in range(routing_result.indices.shape[0]):
                    for k in range(self.config.k):
                        if routing_result.indices[sample_idx, k] == expert_idx:
                            expert_labels.append(batch_labels[sample_idx])
                            break

            if expert_labels:
                expert_labels = jnp.array(expert_labels)
                # Compute entropy of label distribution for this expert
                label_counts = jnp.bincount(expert_labels, minlength=self.num_classes or 10)
                probs = label_counts / jnp.sum(label_counts)
                probs = jnp.where(probs > 0, probs, 1e-10)
                entropy = -jnp.sum(probs * jnp.log(probs))
                specialization_scores = specialization_scores.at[expert_idx].set(entropy)

        return specialization_scores

    def _compute_routing_consistency(self, routing_results: List[Any]) -> float:
        """Compute consistency of routing decisions across batches."""
        # Simple consistency metric: average standard deviation of expert counts
        expert_counts = jnp.array([r.expert_counts for r in routing_results])
        consistency = 1.0 / (1.0 + jnp.std(expert_counts, axis=0).mean())
        return consistency.item()

    def _compute_capacity_efficiency(self, expert_counts: jnp.ndarray) -> float:
        """Compute how efficiently the capacity is being used."""
        # Ideal distribution
        total_samples = jnp.sum(expert_counts)
        ideal_per_expert = total_samples / self.config.num_experts

        # Efficiency = 1 - (variance / ideal_variance)
        variance = jnp.var(expert_counts.astype(float))
        ideal_variance = jnp.var(jnp.full_like(expert_counts, ideal_per_expert))

        efficiency = 1.0 - (variance / (ideal_variance + 1e-10))
        return max(0.0, efficiency.item())


class DataLoader:
    """Efficient data loading utility for JAX."""

    def __init__(self,
                 data: Tuple[jnp.ndarray, jnp.ndarray],
                 batch_size: int,
                 shuffle: bool = True,
                 rng: Optional[jax.Array] = None):
        self.inputs, self.labels = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = rng or random.PRNGKey(42)
        self.indices = jnp.arange(len(self.inputs))

    def __iter__(self) -> Iterator[Tuple[jnp.ndarray, jnp.ndarray]]:
        """Iterate over batches."""
        if self.shuffle:
            self.rng, rng_shuffle = random.split(self.rng)
            self.indices = random.permutation(rng_shuffle, self.indices)

        for i in range(0, len(self.indices), self.batch_size):
            batch_indices = self.indices[i:i + self.batch_size]
            yield self.inputs[batch_indices], self.labels[batch_indices]

    def __len__(self) -> int:
        """Number of batches."""
        return (len(self.inputs) + self.batch_size - 1) // self.batch_size


def create_data_loaders(train_data: Tuple[jnp.ndarray, jnp.ndarray],
                       val_data: Tuple[jnp.ndarray, jnp.ndarray],
                       test_data: Tuple[jnp.ndarray, jnp.ndarray],
                       batch_size: int,
                       rng: jax.Array) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test data loaders."""
    train_loader = DataLoader(train_data, batch_size, shuffle=True, rng=rng)
    val_loader = DataLoader(val_data, batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


class ExperimentTracker:
    """Experiment tracking with Weights & Biases integration."""

    def __init__(self,
                 project_name: str,
                 config: Dict[str, Any],
                 use_wandb: bool = True):
        self.use_wandb = use_wandb
        self.config = config

        if use_wandb:
            wandb.init(project=project_name, config=config)
            logger.info(f"Initialized W&B experiment: {wandb.run.name}")

    def log_metrics(self, metrics: Dict[str, Any], step: int):
        """Log metrics to tracking system."""
        if self.use_wandb:
            wandb.log(metrics, step=step)

        # Also log to console
        console.print(f"[bold blue]Step {step}:[/bold blue]")
        for key, value in metrics.items():
            if isinstance(value, jnp.ndarray):
                value = value.tolist()
            console.print(f"  {key}: {value}")

    def log_evaluation_results(self, eval_metrics: EvaluationMetrics, step: int):
        """Log comprehensive evaluation results."""
        metrics_dict = {
            'eval/accuracy': eval_metrics.accuracy,
            'eval/loss': eval_metrics.loss,
            'eval/routing_entropy': eval_metrics.routing_entropy,
            'eval/load_balance_loss': eval_metrics.load_balance_loss,
            'eval/routing_consistency': eval_metrics.routing_consistency,
            'eval/capacity_efficiency': eval_metrics.capacity_efficiency,
        }

        # Log expert utilization
        for i, util in enumerate(eval_metrics.expert_utilization):
            metrics_dict[f'eval/expert_{i}_utilization'] = util

        # Log expert specialization
        for i, spec in enumerate(eval_metrics.expert_specialization):
            metrics_dict[f'eval/expert_{i}_specialization'] = spec

        # Log per-class accuracy
        if eval_metrics.per_class_accuracy is not None:
            for i, acc in enumerate(eval_metrics.per_class_accuracy):
                metrics_dict[f'eval/class_{i}_accuracy'] = acc

        self.log_metrics(metrics_dict, step)

    def finish(self):
        """Finish experiment tracking."""
        if self.use_wandb:
            wandb.finish()


def plot_training_curves(metrics_history: List[Dict[str, Any]],
                        save_path: Optional[str] = None):
    """Plot comprehensive training curves."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('MoE Training Curves', fontsize=16)

    steps = [m.get('step', i) for i, m in enumerate(metrics_history)]

    # Loss curves
    axes[0, 0].plot(steps, [m.get('train_loss', 0) for m in metrics_history], label='Train Loss')
    axes[0, 0].plot(steps, [m.get('val_loss', 0) for m in metrics_history], label='Val Loss')
    axes[0, 0].set_title('Loss')
    axes[0, 0].legend()

    # Accuracy curves
    axes[0, 1].plot(steps, [m.get('train_accuracy', 0) for m in metrics_history], label='Train Acc')
    axes[0, 1].plot(steps, [m.get('val_accuracy', 0) for m in metrics_history], label='Val Acc')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()

    # Load balancing loss
    axes[0, 2].plot(steps, [m.get('load_balance_loss', 0) for m in metrics_history])
    axes[0, 2].set_title('Load Balance Loss')

    # Routing entropy
    axes[1, 0].plot(steps, [m.get('routing_entropy', 0) for m in metrics_history])
    axes[1, 0].set_title('Routing Entropy')

    # Expert utilization (if available)
    if 'expert_utilization' in metrics_history[0]:
        expert_utils = np.array([m['expert_utilization'] for m in metrics_history])
        for i in range(expert_utils.shape[1]):
            axes[1, 1].plot(steps, expert_utils[:, i], label=f'Expert {i}')
        axes[1, 1].set_title('Expert Utilization')
        axes[1, 1].legend()

    # Learning rate (if available)
    if 'learning_rate' in metrics_history[0]:
        axes[1, 2].plot(steps, [m.get('learning_rate', 0) for m in metrics_history])
        axes[1, 2].set_title('Learning Rate')
        axes[1, 2].set_yscale('log')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved training curves to {save_path}")
    else:
        plt.show()


def plot_confusion_matrix(confusion_mat: jnp.ndarray,
                         class_names: Optional[List[str]] = None,
                         save_path: Optional[str] = None):
    """Plot confusion matrix."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        confusion_mat,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names or [f'Class {i}' for i in range(len(confusion_mat))],
        yticklabels=class_names or [f'Class {i}' for i in range(len(confusion_mat))]
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")
    else:
        plt.show()


def print_evaluation_report(eval_metrics: EvaluationMetrics,
                           class_names: Optional[List[str]] = None):
    """Print comprehensive evaluation report."""
    table = Table(title="MoE Evaluation Report")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")

    table.add_row("Accuracy", ".4f")
    table.add_row("Loss", ".4f")
    table.add_row("Routing Entropy", ".4f")
    table.add_row("Load Balance Loss", ".4f")
    table.add_row("Routing Consistency", ".4f")
    table.add_row("Capacity Efficiency", ".4f")

    console.print(table)

    # Expert utilization table
    util_table = Table(title="Expert Utilization")
    util_table.add_column("Expert", style="cyan")
    util_table.add_column("Utilization", style="magenta")

    for i, util in enumerate(eval_metrics.expert_utilization):
        util_table.add_row(f"Expert {i}", ".4f")

    console.print(util_table)

    # Per-class accuracy (if available)
    if eval_metrics.per_class_accuracy is not None:
        class_table = Table(title="Per-Class Accuracy")
        class_table.add_column("Class", style="cyan")
        class_table.add_column("Accuracy", style="magenta")

        for i, acc in enumerate(eval_metrics.per_class_accuracy):
            class_name = class_names[i] if class_names else f"Class {i}"
            class_table.add_row(class_name, ".4f")

        console.print(class_table)


def save_config(config: MoEConfig, path: str):
    """Save configuration to JSON."""
    config_dict = {
        'input_dim': config.input_dim,
        'output_dim': config.output_dim,
        'num_experts': config.num_experts,
        'k': config.k,
        'capacity_factor': config.capacity_factor,
        'router_noise_epsilon': config.router_noise_epsilon,
        'router_jitter_epsilon': config.router_jitter_epsilon,
        'load_balance_temperature': config.load_balance_temperature,
        'expert_hidden_dims': config.expert_hidden_dims,
        'expert_activation': config.expert_activation,
        'expert_dropout_rate': config.expert_dropout_rate,
        'use_expert_parallelism': config.use_expert_parallelism,
        'dtype': str(config.dtype)
    }

    with open(path, 'w') as f:
        json.dump(config_dict, f, indent=2)

    logger.info(f"Saved configuration to {path}")


def load_config(path: str) -> MoEConfig:
    """Load configuration from JSON."""
    with open(path, 'r') as f:
        config_dict = json.load(f)

    # Convert string dtype back to jnp.dtype
    dtype_str = config_dict.pop('dtype')
    if dtype_str == 'float32':
        dtype = jnp.float32
    elif dtype_str == 'float64':
        dtype = jnp.float64
    else:
        dtype = jnp.float32

    return MoEConfig(**config_dict, dtype=dtype)


# Example usage functions
def create_mnist_data_loaders(batch_size: int = 128,
                             rng: Optional[jax.Array] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create MNIST data loaders (requires torchvision or similar)."""
    # This would normally load actual MNIST data
    # For now, return dummy data loaders
    rng = rng or random.PRNGKey(42)

    # Dummy data
    num_samples = 60000
    input_dim = 784
    num_classes = 10

    # Generate dummy data
    inputs = random.normal(rng, (num_samples, input_dim)) * 0.1
    labels = random.randint(random.split(rng)[1], (num_samples,), 0, num_classes)

    # Split into train/val/test
    train_size = 50000
    val_size = 8000
    test_size = 2000

    train_data = (inputs[:train_size], labels[:train_size])
    val_data = (inputs[train_size:train_size+val_size], labels[train_size:train_size+val_size])
    test_data = (inputs[train_size+val_size:train_size+val_size+test_size],
                labels[train_size+val_size:train_size+val_size+test_size])

    return create_data_loaders(train_data, val_data, test_data, batch_size, rng)


def run_example_training(config: MoEConfig,
                        train_loader: DataLoader,
                        val_loader: DataLoader,
                        num_epochs: int = 10,
                        log_interval: int = 100,
                        use_wandb: bool = False) -> TrainingState:
    """Example training loop with comprehensive logging."""
    from .moe import MoETrainer, create_learning_rate_schedule

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[RichHandler(console=console)]
    )

    # Setup experiment tracking
    tracker = ExperimentTracker("jax-moe-example", OmegaConf.to_container(config), use_wandb=use_wandb)

    # Create model and trainer
    lr_schedule = create_learning_rate_schedule(
        base_lr=1e-3,
        warmup_steps=1000,
        decay_steps=num_epochs * len(train_loader)
    )

    trainer = MoETrainer(config, lr_schedule, aux_loss_weight=0.01)
    rng = random.PRNGKey(42)
    state = trainer.create_train_state(rng)

    console.print(f"[bold green]Starting training with config:[/bold green]")
    console.print(OmegaConf.to_yaml(config))

    metrics_history = []

    try:
        for epoch in range(num_epochs):
            console.print(f"\n[bold blue]Epoch {epoch + 1}/{num_epochs}[/bold blue]")

            # Training loop
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console
            ) as progress:
                train_task = progress.add_task("Training...", total=len(train_loader))

                epoch_metrics = []
                for batch_idx, (inputs, labels) in enumerate(train_loader):
                    batch = {'inputs': inputs, 'labels': labels}
                    state, metrics = trainer.train_step(state, batch)
                    epoch_metrics.append(metrics)

                    if batch_idx % log_interval == 0:
                        tracker.log_metrics({
                            'step': state.step,
                            'train_loss': metrics.loss,
                            'train_accuracy': metrics.accuracy,
                            'load_balance_loss': metrics.load_balance_loss,
                            'routing_entropy': metrics.routing_entropy,
                        }, state.step)

                    progress.update(train_task, advance=1)

            # Compute epoch averages
            avg_train_metrics = {
                'train_loss': np.mean([m.loss for m in epoch_metrics]),
                'train_accuracy': np.mean([m.accuracy for m in epoch_metrics]),
                'train_load_balance_loss': np.mean([m.load_balance_loss for m in epoch_metrics]),
                'train_routing_entropy': np.mean([m.routing_entropy for m in epoch_metrics]),
            }

            # Validation
            val_metrics = []
            for inputs, labels in val_loader:
                batch = {'inputs': inputs, 'labels': labels}
                metrics = trainer.eval_step(state.params, batch)
                val_metrics.append(metrics)

            avg_val_metrics = {
                'val_loss': np.mean([m.loss for m in val_metrics]),
                'val_accuracy': np.mean([m.accuracy for m in val_metrics]),
                'val_load_balance_loss': np.mean([m.load_balance_loss for m in val_metrics]),
                'val_routing_entropy': np.mean([m.routing_entropy for m in val_metrics]),
            }

            # Log epoch metrics
            epoch_log = {
                'epoch': epoch + 1,
                'step': state.step,
                **avg_train_metrics,
                **avg_val_metrics
            }
            metrics_history.append(epoch_log)
            tracker.log_metrics(epoch_log, state.step)

            console.print(".4f")

    except KeyboardInterrupt:
        console.print("\n[bold yellow]Training interrupted by user[/bold yellow]")

    finally:
        tracker.finish()

    return state


if __name__ == "__main__":
    # Example usage
    config = MoEConfig(
        input_dim=784,
        output_dim=10,
        num_experts=8,
        k=4
    )

    # Create dummy data loaders
    train_loader, val_loader, test_loader = create_mnist_data_loaders()

    # Run training example
    final_state = run_example_training(config, train_loader, val_loader, num_epochs=2)

    console.print(f"[bold green]Training completed![/bold green]")
    console.print(f"Final step: {final_state.step}")
