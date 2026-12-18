"""Turn a motion request into ordered local captions and Temporal Mix boundaries."""

from dataclasses import dataclass
import json
import math

import torch


DEFAULT_PLANNER = "Qwen/Qwen2.5-3B-Instruct"

PLANNER_INSTRUCTIONS = """You plan human movement for a motion generator.
Return only JSON with a nonempty "phases" array in chronological order.
Each phase has "text" (a short standalone English sentence starting with "A person")
and "weight" (a positive number giving its relative duration). Use equal weights
unless the request specifies timing or some actions clearly need more time.
Keep the requested side, direction, number of degrees, style and repetition.
Split only sequential actions. Keep simultaneous actions together, including
"while" and "at the same time". Keep a single dance or complex action intact.
Resolve references from context. Never invent a preparatory or finishing action.
Example: Before walking forward, a person raises their right hand above their head.
{"phases":[{"text":"A person raises their right hand above their head.","weight":1},
{"text":"A person walks forward.","weight":1}]}
Example: A person waves while walking backward.
{"phases":[{"text":"A person waves while walking backward.","weight":1}]}"""


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Phase timing must use finite numbers")
    return value


@dataclass(frozen=True)
class MotionPlan:
    texts: tuple[str, ...]
    boundaries: tuple[int, ...]
    horizon: int

    def captions(self, prompt):
        """A single phase uses ordinary sampling with only the original prompt."""
        return [prompt, *self.texts] if self.boundaries else [prompt]

    def as_dict(self, fps):
        edges = (0, *self.boundaries, self.horizon)
        return {
            "duration": self.horizon / fps,
            "phases": [
                {"text": text, "start": edges[i] / fps, "end": edges[i + 1] / fps}
                for i, text in enumerate(self.texts)
            ],
        }


def parse_plan(data, fps, horizon=None, *, relative=False):
    """Manual plans use seconds. Planner weights share the requested frame budget."""
    phases = data.get("phases") if isinstance(data, dict) else None
    if not isinstance(phases, list) or not phases:
        raise ValueError("Expected a nonempty phases array")
    texts = []
    for phase in phases:
        text = phase.get("text") if isinstance(phase, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each phase needs nonempty text")
        texts.append(text.strip())

    if relative:
        weights = [_number(phase.get("weight")) for phase in phases]
        if not horizon or min(weights) <= 0 or not math.isfinite(sum(weights)):
            raise ValueError("Use positive phase weights and a positive horizon")
        duration = sum(weights)
        ends = []
        elapsed = 0
        for weight in weights:
            elapsed += weight
            ends.append(elapsed)
    else:
        duration = _number(data.get("duration"))
        ends = []
        previous = 0
        for phase in phases:
            start = _number(phase.get("start"))
            end = _number(phase.get("end"))
            if not math.isclose(start, previous, abs_tol=1e-8) or end <= start:
                raise ValueError("Phases must be consecutive positive intervals starting at zero")
            ends.append(end)
            previous = end
        if not math.isclose(previous, duration, abs_tol=1e-8):
            raise ValueError("The last phase must end at the plan duration")
        frames = round(duration * fps)
        if horizon is not None and horizon != frames:
            raise ValueError(f"Plan duration requires --horizon {frames} at {fps:g} fps")
        horizon = frames

    if horizon < 1:
        raise ValueError("Plan duration must span at least one transition")
    edges = [0, *(round(end / duration * horizon) for end in ends[:-1]), horizon]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("Each phase must span at least one transition after rounding")
    return MotionPlan(tuple(texts), tuple(edges[1:-1]), horizon)


def load_planner(model_name, device):
    """Load the tokenizer and instruction model for reuse across prompts."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    planner = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map={"": str(device)}).eval()
    return tokenizer, planner


@torch.inference_mode()
def plan_with_loaded_model(prompt, fps, horizon, tokenizer, planner, device):
    """Use a loaded instruction model to split the prompt into timed phases."""
    messages = [{"role": "system", "content": PLANNER_INSTRUCTIONS}, {"role": "user", "content": prompt}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat, add_special_tokens=False, return_tensors="pt").to(device)
    output = planner.generate(**inputs, max_new_tokens=1024, do_sample=False)
    reply = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    reply = reply.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return parse_plan(json.loads(reply), fps, horizon, relative=True)
    except ValueError as error:
        raise ValueError(f"Invalid planner output ({error}). Supply explicit timing via --mix-plan.") from error


def plan_motion(prompt, fps, horizon, model_name, device):
    """Load the planner for a one-off request from the CLI."""
    tokenizer, planner = load_planner(model_name, device)
    return plan_with_loaded_model(prompt, fps, horizon, tokenizer, planner, device)
