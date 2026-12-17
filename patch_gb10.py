"""Let SM12x (GB10) use the fork's SM90 kernel routes. Fails if a target moved."""
import os
import vllm

ROOT = os.path.join(os.path.dirname(vllm.__file__), "models/mistral/mistral_large5/nvidia")
SM90_OR_SM12X = ("(current_platform.is_device_capability(90)"
                 " or current_platform.is_device_capability_family(120))")
PATCHES = [
    # Sparse MQA: its Triton kernels are architecture-generic.
    ("sparse_mqa.py", "return capability.major in (9, 10)", "return capability.major in (9, 10, 12)"),
    # Routed experts: packed MXFP4 -> upstream Mxfp4MoEMethod (as on Hopper)...
    ("mxfp4_routed_experts.py", "            if current_platform.is_device_capability(90):\n                if self.packed_routed_experts:",
     f"            if {SM90_OR_SM12X}:\n                if self.packed_routed_experts:"),
    # ...on the Humming backend, which has SM120/SM121 kernels.
    ("moe.py", "            and current_platform.is_device_capability(90)\n        ):\n            moe_config.moe_backend = \"humming\"",
     f"            and {SM90_OR_SM12X}\n        ):\n            moe_config.moe_backend = \"humming\""),
]
for name, old, new in PATCHES:
    path = os.path.join(ROOT, name)
    src = open(path).read()
    assert src.count(old) == 1, f"{name}: patch target found {src.count(old)} times"
    open(path, "w").write(src.replace(old, new))
    print("patched", name)
