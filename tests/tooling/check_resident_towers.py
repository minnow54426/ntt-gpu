"""Exercise the full tower-count range on the CPU transport."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests/oracle'))
from benchmark_report import validate_jsonl
from ntt_oracle import find_primes, find_psi


def check_counts(program, timing, n=64, bits=30):
    primes = find_primes(n, 40, bits)
    params = [f'{q} {find_psi(q, n)}\n' for q in primes]
    with TemporaryDirectory() as tmp:
        vector = Path(tmp) / 'parameters.txt'
        for k in range(1, 41):
            vector.write_text(f'{n} {k}\n' + ''.join(params[:k]) + 'COEFFS\n' + '0\n' * n)
            raw = subprocess.check_output([program, vector, '1', '2'], text=True)
            workload = validate_jsonl(raw, bits, n, k, timing)['workload']
            if workload.get('simulation') is not True or workload['moduli'] != primes[:k]:
                raise AssertionError(f'wrong host workload for K={k}')
    print(f'{timing}: K=1..40 passed for N={n}, {bits} bits (CPU only)', flush=True)
