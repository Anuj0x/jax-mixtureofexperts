#!/usr/bin/env python3
"""
Complete example script for training a Mixture of Experts model on MNIST.

This script demonstrates:
- Complete training pipeline with JAX MoE
- Advanced configuration and monitoring
- Evaluation and visualization
- Best practices for production use

Usage:
    python examples/train_moe.py --config configs/moe_config.yaml
"""

import os
import logging
from pathlib import Path
from typing import Optional

import hydra
from omegaconf import DictConfig, OmegaConf
import jax
import jax.numpy as jnp

from src.moe import MoEConfig, create_learning_rate_schedule, quick_start_example
from src.utils import (
    create_mnist_data_loaders,
    run_example_training,
    MoEEvaluator,
    print_evaluation_report,
    plot_training_curves,
    save_config,
    ExperimentTracker
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="moe_config")
def main(cfg: DictConfig) -> None:
    """Main training function with Hydra configuration."""
    logger.info(f"Starting MoE training with config:\n{OmegaConf.to_yaml(cfg)}")

    # Convert OmegaConf to MoEConfig
    moe_config = MoEConfig(
        input_dim=cfg.model.input_dim,
        output_dim=cfg.model.output_dim,
        num_experts=cfg.model.num_experts,
        k=cfg.model.k,
        capacity_factor=cfg.model.capacity_factor,
        router_noise_epsilon=cfg.model.router_noise_epsilon,
        router_jitter_epsilon=cfg.model.router_jitter_epsilon,
        load_balance_temperature=cfg.model.load_balance_temperature,
        expert_hidden_dims=list(cfg.model.expert_hidden_dims),
        expert_activation=cfg.model.expert_activation,
        expert_dropout_rate=cfg.model.expert_dropout_rate,
        use_expert_parallelism=cfg.model.use_expert_parallelism,
        dtype=getattr(jnp, cfg.model.dtype)
    )

    # Setup experiment tracking
    exp_name = f"moe_{moe_config.num_experts}experts_{moe_config.k}topk"
    tracker = ExperimentTracker(
        project_name="jax-moe-mnist",
        config=OmegaConf.to_container(cfg),
        use_wandb=cfg.training.use_wandb
    )

    # Save configuration
    config_path = Path(cfg.training.output_dir) / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    save_config(moe_config, str(config_path))

    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader, test_loader = create_mnist_data_loaders(
        batch_size=cfg.training.batch_size,
        rng=jax.random.PRNGKey(cfg.training.seed)
    )

    # Run training
    logger.info("Starting training...")
    try:
        final_state = run_example_training(
            config=moe_config,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=cfg.training.num_epochs,
            log_interval=cfg.training.log_interval,
            use_wandb=cfg.training.use_wandb
        )

        # Save final checkpoint
        checkpoint_path = Path(cfg.training.output_dir) / "final_checkpoint.pkl"
        from src.moe import save_checkpoint
        save_checkpoint(final_state, str(checkpoint_path))
        logger.info(f"Saved final checkpoint to {checkpoint_path}")

        # Comprehensive evaluation
        logger.info("Running comprehensive evaluation...")
        model = quick_start_example()[0]  # Get model instance
        evaluator = MoEEvaluator(moe_config, num_classes=10)
        eval_metrics = evaluator.evaluate(
            final_state.params,
            test_loader,
            model,
            num_batches=None  # Evaluate on full test set
        )

        # Log final evaluation results
        tracker.log_evaluation_results(eval_metrics, final_state.step)

        # Print detailed report
        print_evaluation_report(eval_metrics)

        # Save evaluation results
        eval_path = Path(cfg.training.output_dir) / "evaluation_results.json"
        import json
        with open(eval_path, 'w') as f:
            json.dump({
                'accuracy': eval_metrics.accuracy,
                'loss': eval_metrics.loss,
                'routing_entropy': eval_metrics.routing_entropy,
                'load_balance_loss': eval_metrics.load_balance_loss,
                'routing_consistency': eval_metrics.routing_consistency,
                'capacity_efficiency': eval_metrics.capacity_efficiency,
                'expert_utilization': eval_metrics.expert_utilization.tolist(),
                'expert_specialization': eval_metrics.expert_specialization.tolist(),
            }, f, indent=2)

        logger.info(f"Saved evaluation results to {eval_path}")

        # Generate plots
        plots_dir = Path(cfg.training.output_dir) / "plots"
        plots_dir.mkdir(exist_ok=True)

        # Note: plot_training_curves would need metrics_history from training
        # For now, we'll skip this as it requires modifying the training loop

        logger.info("Training completed successfully! 🎉")

    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise
    finally:
        tracker.finish()


if __name__ == "__main__":
    # Ensure we're in the right directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir.parent)

    main()
