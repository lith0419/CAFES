"""Isolate PySCF logging for tests that import legacy libDMET internals."""

import unittest


class LegacyLibDmetTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        from pyscf.lib import logger

        # Legacy libDMET changes flush on import and in some solver calls.
        self.addCleanup(setattr, logger, 'flush', logger.flush)
