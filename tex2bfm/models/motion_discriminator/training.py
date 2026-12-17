"""Common CLI, positive examples and optimizer for all motion training loops."""

import math

import torch

from .model import MotionDiscriminator, adversarial_losses, project_rotations


def add_discriminator_args(parser, *, direct=False):
    group = parser.add_argument_group("Motion discriminator")
    group.add_argument("--adversarial-weight", type=float, default=0.)
    group.add_argument("--feature-matching-weight", type=float, default=0.)
    group.add_argument("--adversarial-ramp-steps", type=int, default=500)
    group.add_argument("--discriminator-width", type=int, default=256)
    group.add_argument("--discriminator-lr", type=float, default=1e-4)
    if direct:
        group.set_defaults(discriminator_real="gt")
    else:
        group.add_argument("--discriminator-real", choices=("surrogate", "gt"), default="surrogate",
                           help="Use surrogate(z_gt) or recorded poses as positive examples")


def validate_discriminator_args(parser, args):
    weights = (args.adversarial_weight, args.feature_matching_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights):
        parser.error("Adversarial and feature matching weights must be finite and nonnegative")
    if any(weights) and hasattr(args, "reference_model") and not args.reference_model:
        parser.error("Adversarial and feature matching losses require --reference-model")
    if args.discriminator_width < 1 or args.adversarial_ramp_steps < 0:
        parser.error("Use positive discriminator width and nonnegative ramp steps")
    if not math.isfinite(args.discriminator_lr) or args.discriminator_lr <= 0:
        parser.error("Use a positive finite discriminator learning rate")


class AdversarialTraining:
    """Own D separately from the generator so D never enters EMA or inference."""

    @classmethod
    def create(cls, args, schema, mean, std):
        if not (args.adversarial_weight or args.feature_matching_weight):
            return None
        return cls(args, schema, mean, std)

    def __init__(self, args, schema, mean, std):
        self.schema, self.mean, self.std = schema, mean, std.clamp_min(.01)
        self.config = dict(real=args.discriminator_real, adversarial_weight=args.adversarial_weight,
                           feature_matching_weight=args.feature_matching_weight,
                           ramp_steps=args.adversarial_ramp_steps, discriminator_lr=args.discriminator_lr,
                           discriminator_width=args.discriminator_width)
        # Match generator initialization and subsequent noise across ablations.
        with torch.random.fork_rng(devices=[]):
            self.model = MotionDiscriminator(schema.r_gen_dim, args.discriminator_width).to(mean.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.discriminator_lr, betas=(0., .9))
        self.ramp = 1.

    def begin(self, step):
        self.optimizer.zero_grad(set_to_none=True)
        self.ramp = min(1., step / max(1, self.config["ramp_steps"]))

    def step(self, scaler=None):
        if not any(p.grad is not None for p in self.model.parameters()):
            return self.mean.new_zeros(())
        if scaler is not None:
            scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        if scaler is None:
            self.optimizer.step()
        else:
            scaler.step(self.optimizer)
        return norm

    def loss(self, fake, target, mask, *, surrogate=None, z_gt=None, initial=None):
        """Return G's additional loss and metrics. Only the hinge term trains D."""
        with torch.autocast(fake.device.type, enabled=False):
            valid = mask.any(1)
            if not valid.any():
                return self.empty(fake)
            fake, mask = fake[valid].float(), mask[valid]
            if self.config["real"] == "surrogate":
                with torch.no_grad():
                    real, _ = surrogate(z_gt[valid].float(), initial[valid].float(), mask)
            else:
                real = project_rotations(target[valid].float(), self.schema)
                fake = project_rotations(fake, self.schema)
            training = torch.is_grad_enabled()
            self.model.train(training)
            terms = adversarial_losses(self.model, (real - self.mean) / self.std, (fake - self.mean) / self.std, mask)
            ramp = self.ramp if training else 1.
            extra = ramp * (self.config["adversarial_weight"] * terms["adversarial"]
                            + self.config["feature_matching_weight"] * terms["feature_matching"])
            return extra, terms

    @staticmethod
    def empty(like):
        zero = like.new_zeros(())
        return zero, dict.fromkeys(("discriminator", "score_real", "score_fake", "adversarial", "feature_matching"), zero)

    def checkpoint(self):
        return {"motion_discriminator": self.config, "discriminator_state": self.model.state_dict()}
