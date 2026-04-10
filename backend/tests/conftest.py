"""
Pytest configuration and fixtures for MiroFish backend tests.

Pre-mocks legacy Zep Cloud modules that have been removed as part of the
Graphiti/Neo4j migration. This allows tests for new services to run without
the old zep_cloud dependency.
"""

import sys
from unittest.mock import MagicMock

# Stub out zep_cloud and its submodules so that old service files that haven't
# been migrated yet don't block test collection.
_ZEP_MODULES = [
    'zep_cloud',
    'zep_cloud.client',
    'zep_cloud.types',
]
for _mod in _ZEP_MODULES:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()
