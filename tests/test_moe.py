#!/usr/bin/env python3
"""
Basic tests for JAX MoE implementation.

This module contains unit tests and integration tests for the MoE model.
Run with: python -m pytest tests/test_moe.py -v
"""

import jax
import jax.numpy as jnp
import jax.random as random
import pytest
import numpy as np

from src.moe import MoEConfig, MixtureOfExperts, MoETrainer, RoutingResult
from src.utils import DataLoader, MoEEvaluator


class TestMoEConfig:
    """Test MoE configuration."""

    def test_valid_config(self):
        """Test valid configuration creation."""
        config = MoEConfig(
            input_dim=64,
            output_dim=10,
            num_experts=4,
            k=2
        )
        assert config.input_dim == 64
        assert config.output_dim == 10
        assert config.num_experts == 4
        assert config.k == 2

    def test_invalid_config(self):
        """Test invalid configuration raises error."""
        with pytest.raises(ValueError):
            MoEConfig(
                input_dim=64,
                output_dim=10,
                num_experts=4,
                k=6  # k > num_experts
            )


class TestMixtureOfExperts:
    """Test MoE model functionality."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return MoEConfig(
            input_dim=32,
            output_dim=5,
            num_experts=4,
            k=2,
            expert_hidden_dims=[16]
        )

    @pytest.fixture
    def model(self, config):
        """Create test model."""
        return MixtureOfExperts(config)

    def test_model_initialization(self, model, config):
        """Test model initialization."""
        rng = random.PRNGKey(42)
        dummy_input = jnp.ones((1, config.input_dim))

        variables = model.init(rng, dummy_input)
        assert 'params' in variables

        # Check parameter shapes
        params = variables['params']
        assert 'router' in params
        assert 'experts' in params
        assert len(params['experts']) == config.num_experts

    def test_forward_pass(self, model, config):
        """Test forward pass."""
        rng = random.PRNGKey(42)
        batch_size = 8
        x = jnp.ones((batch_size, config.input_dim))

        variables = model.init(rng, x)
        output, routing_result = model.apply(variables, x)

        assert output.shape == (batch_size, config.output_dim)
        assert isinstance(routing_result, RoutingResult)
        assert routing_result.weights.shape == (batch_size, config.k)
        assert routing_result.indices.shape == (batch_size, config.k)
        assert routing_result.expert_counts.shape == (config.num_experts,)

    def test_routing_properties(self, model, config):
        """Test routing properties."""
        rng = random.PRNGKey(42)
        batch_size = 16
        x = random.normal(rng, (batch_size, config.input_dim))

        variables = model.init(rng, x)
        output, routing_result = model.apply(variables, x)

        # Check routing weights sum to reasonable values
        weights_sum = jnp.sum(routing_result.weights, axis=-1)
        assert jnp.all(weights_sum <= 1.1)  # Allow small numerical tolerance

        # Check expert counts are reasonable
        total_routed = jnp.sum(routing_result.expert_counts)
        expected_total = batch_size * config.k
        assert abs(total_routed - expected_total) < 1e-6


class TestMoETrainer:
    """Test MoE trainer functionality."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return MoEConfig(
            input_dim=16,
            output_dim=3,
            num_experts=4,
            k=2,
            expert_hidden_dims=[8]
        )

    @pytest.fixture
    def trainer(self, config):
        """Create test trainer."""
        from src.moe import create_learning_rate_schedule
        lr_schedule = create_learning_rate_schedule(1e-3, 10, 100)
        return MoETrainer(config, lr_schedule)

    def test_trainer_initialization(self, trainer, config):
        """Test trainer initialization."""
        rng = random.PRNGKey(42)
        state = trainer.create_train_state(rng)

        assert state.step == 0
        assert 'router' in state.params
        assert 'experts' in state.params

    def test_train_step(self, trainer, config):
        """Test training step."""
        rng = random.PRNGKey(42)
        state = trainer.create_train_state(rng)

        # Create dummy batch
        batch = {
            'inputs': jnp.ones((4, config.input_dim)),
            'labels': jnp.array([0, 1, 2, 0])
        }

        new_state, metrics = trainer.train_step(state, batch)

        assert new_state.step == 1
        assert isinstance(metrics.loss, float)
        assert isinstance(metrics.accuracy, float)
        assert metrics.accuracy >= 0.0 and metrics.accuracy <= 1.0


class TestDataLoader:
    """Test data loading functionality."""

    def test_data_loader(self):
        """Test basic data loader functionality."""
        # Create dummy data
        inputs = jnp.ones((100, 10))
        labels = jnp.arange(100) % 5
        data = (inputs, labels)

        loader = DataLoader(data, batch_size=10, shuffle=False)

        batches = list(loader)
        assert len(batches) == 10

        for batch_inputs, batch_labels in batches:
            assert batch_inputs.shape == (10, 10)
            assert batch_labels.shape == (10,)


class TestMoEEvaluator:
    """Test MoE evaluator functionality."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return MoEConfig(
            input_dim=16,
            output_dim=3,
            num_experts=4,
            k=2,
            expert_hidden_dims=[8]
        )

    @pytest.fixture
    def evaluator(self, config):
        """Create test evaluator."""
        return MoEEvaluator(config, num_classes=3)

    def test_evaluator_creation(self, evaluator, config):
        """Test evaluator creation."""
        assert evaluator.config == config
        assert evaluator.num_classes == 3

    def test_metrics_computation(self, evaluator, config):
        """Test metrics computation."""
        # Create dummy data
        inputs = jnp.ones((20, config.input_dim))
        labels = jnp.arange(20) % config.output_dim
        test_data = [(inputs[i:i+4], labels[i:i+4]) for i in range(0, 20, 4)]

        # Create dummy model and params
        model = MixtureOfExperts(config)
        rng = random.PRNGKey(42)
        variables = model.init(rng, inputs[:1])
        params = variables['params']

        metrics = evaluator.evaluate(params, test_data, model, num_batches=5)

        assert isinstance(metrics.accuracy, float)
        assert isinstance(metrics.loss, float)
        assert metrics.accuracy >= 0.0 and metrics.accuracy <= 1.0
        assert len(metrics.expert_utilization) == config.num_experts


class TestIntegration:
    """Integration tests for the complete pipeline."""

    def test_quick_start_example(self):
        """Test quick start example runs without errors."""
        from src.moe import quick_start_example

        model, trainer, state = quick_start_example()

        assert isinstance(model, MixtureOfExperts)
        assert isinstance(trainer, MoETrainer)
        assert state.step == 0

    def test_end_to_end_training(self):
        """Test end-to-end training pipeline."""
        # Small configuration for fast testing
        config = MoEConfig(
            input_dim=8,
            output_dim=3,
            num_experts=4,
            k=2,
            expert_hidden_dims=[4]
        )

        from src.moe import create_learning_rate_schedule
        lr_schedule = create_learning_rate_schedule(1e-3, 5, 50)
        trainer = MoETrainer(config, lr_schedule)

        rng = random.PRNGKey(42)
        state = trainer.create_train_state(rng)

        # Create small dummy dataset
        inputs = random.normal(rng, (40, config.input_dim))
        labels = random.randint(random.split(rng)[1], (40,), 0, config.output_dim)
        train_data = [(inputs[i:i+8], labels[i:i+8]) for i in range(0, 32, 8)]
        val_data = [(inputs[32:], labels[32:])]

        # Run a few training steps
        for _ in range(3):
            for batch_inputs, batch_labels in train_data:
                batch = {'inputs': batch_inputs, 'labels': batch_labels}
                state, metrics = trainer.train_step(state, batch)

                assert not jnp.isnan(metrics.loss)
                assert metrics.accuracy >= 0.0

        # Run evaluation
        eval_metrics = []
        for batch_inputs, batch_labels in val_data:
            batch = {'inputs': batch_inputs, 'labels': batch_labels}
            metrics = trainer.eval_step(state.params, batch)
            eval_metrics.append(metrics)

        avg_accuracy = np.mean([m.accuracy for m in eval_metrics])
        assert avg_accuracy >= 0.0 and avg_accuracy <= 1.0

        print(".3f")


if __name__ == "__main__":
    pytest.main([__file__])
