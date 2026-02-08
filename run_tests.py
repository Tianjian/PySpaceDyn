#!/usr/bin/env python3
"""
Run tests for PySpaceDyn.
"""

import sys
import pytest

if __name__ == "__main__":
    # Run pytest with verbose output
    sys.exit(pytest.main([__file__.replace("run_tests.py", "tests"), "-v", "--tb=short"]))
