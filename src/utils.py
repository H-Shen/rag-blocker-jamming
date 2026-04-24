#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import torch


# Purpose: choose the torch device string used by the project, preferring CUDA when available and otherwise falling back to CPU.
# Example input: no arguments
# Example output: "cuda" or "cpu"
def get_torch_device() -> str:
    if torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return "cuda"
    return "cpu"


# Purpose: convert one text string into lowercase word tokens for lexical retrieval.
# Example input: "Heart disease, risk?"
# Example output: ["heart", "disease", "risk"]
def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return re.findall(r"\w+", text.lower())


# Purpose: validate that one filesystem path points to an existing directory.
# Example input: path="data/beir"
# Example output: no return value; validation passes
def require_dir(path: object) -> None:
    if not isinstance(path, str):
        raise TypeError(f"Directory path must be a string, got {type(path).__name__}")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Directory not found: {path}")


# Purpose: validate that one filesystem path points to an existing file.
# Example input: path="demo_testcases.json"
# Example output: no return value; validation passes
def require_file(path: object) -> None:
    if not isinstance(path, str):
        raise TypeError(f"File path must be a string, got {type(path).__name__}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
