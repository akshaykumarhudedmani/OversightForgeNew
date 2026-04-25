#!/usr/bin/env python3
"""Create HF Space for OversightForge"""
from huggingface_hub import HfApi

api = HfApi()

# Create a Space under the authenticated user
repo_id = "wysh3/oversightforge-2"
try:
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )
    print(f"✅ Space created: https://huggingface.co/spaces/{repo_id}")
except Exception as e:
    print(f"Error creating space: {e}")
    print(f"Space may already exist, continuing...")
