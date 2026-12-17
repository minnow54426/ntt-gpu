"""Boundary and malformed input checks for the independent oracle."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'oracle'))
from ntt_oracle import crt_reconstruct, find_primes, read_vector_file


class VectorTests(unittest.TestCase):
    def test_inclusive_prime_boundary(self):
        self.assertEqual(find_primes(16384, 1, 17), [65537])
        self.assertEqual(find_primes(2, 2, 5), [17, 29])

    def test_invalid_basis_and_coefficients(self):
        with self.assertRaises(ValueError):
            crt_reconstruct([1, 1], [5, 5])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vector'
            for text in ('2 2 5 2 5 2 COEFFS 1 2', '2 1 5 2 COEFFS 5 6',
                         '2 1 5 2 COEFFS -1 0', '2 1 5 2 COEFFS 0 0 extra'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_vector_file(path)
            path.write_text('2 2 5 2 13 5 COEFFS 00064 0')
            self.assertEqual(read_vector_file(path)[3], [64, 0])
