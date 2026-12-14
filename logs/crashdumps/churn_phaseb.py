#!/usr/bin/env python3
import torch
x = torch.randn(256, 256, device="cuda")
y = x @ x
print("phase-b: launch succeeded, y sum", float(y.sum()), flush=True)
