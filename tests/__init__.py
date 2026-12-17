"""Test suite. Imported by pytest before any conftest.py."""

import warnings

# langgraph emits a pending-deprecation warning at import time, before
# pytest's own filters apply. It concerns langgraph's defaults, not our code.
warnings.filterwarnings("ignore", message=".*allowed_objects.*")
