"""Shared temporal discriminator for physical motion sequences."""

from .model import MotionDiscriminator, adversarial_losses
from .training import AdversarialTraining, add_discriminator_args, validate_discriminator_args
from .execution import command_execution, execution_loss

__all__ = [
    "MotionDiscriminator", "adversarial_losses", "AdversarialTraining", "add_discriminator_args",
    "validate_discriminator_args", "command_execution", "execution_loss",
]
