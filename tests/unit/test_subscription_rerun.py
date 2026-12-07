import unittest
from subscription_queue import identity

class RerunIdentityTests(unittest.TestCase):
    def test_explicit_rerun_is_distinct_and_idempotent(self):
        request='124f0d62-4d3e-4499-a086-740c6342aa60'
        original=identity('parent','source');rerun=identity('parent','source',request)
        self.assertNotEqual(original,rerun)
        self.assertEqual(rerun,identity('parent','source',request))
        self.assertEqual(original,identity('parent','source'))
    def test_invalid_request_is_rejected(self):
        with self.assertRaises(ValueError):identity('parent','source','bad')
