"""Weight tampering attacks used to synthesise the malicious dataset rows."""

from .attacks import (  # noqa: F401
    ATTACK_INDEX,
    ATTACKS,
    AttackSpec,
    apply_lsb_,
    apply_quantization_,
    apply_uniform_noise_,
    get_attack,
    iter_float_tensors,
    tamper_state_dict,
)

__all__ = [
    "ATTACK_INDEX",
    "ATTACKS",
    "AttackSpec",
    "apply_lsb_",
    "apply_quantization_",
    "apply_uniform_noise_",
    "get_attack",
    "iter_float_tensors",
    "tamper_state_dict",
]
