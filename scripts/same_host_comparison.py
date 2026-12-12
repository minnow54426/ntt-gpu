"""Collect and revalidate a same-host OpenFHE/CUDA comparison after native gates.

The ratio of CPU/public-call medians is a full-call comparison. The separate
CPU/device-event ratio excludes GPU transfers and is never called a speedup.
"""
import csv
from itertools import product
import json
import math
import os
from pathlib import Path

from benchmark_batch import SCOPES, atomic_json, digest, vector_name
from benchmark_report import validate_jsonl

SCHEDULE = 'group_twiddle_ct'
ORDER = ('openfhe', 'gpu-public', 'events', 'events', 'gpu-public', 'openfhe')
WARMUPS, SAMPLES = 5, 50
OPERATIONS = {'forward': ('cpu_openfhe_forward', 'gpu_forward'),
              'inverse': ('cpu_openfhe_inverse', 'gpu_inverse'),
              'pointwise': ('cpu_openfhe_pointwise', 'gpu_pointwise'),
              'multiply': ('cpu_openfhe_multiply', 'gpu_fused_multiply')}
INPUT_KEYS = ('n', 'towers', 'moduli', 'roots', 'seed', 'input_policy', 'setup_included')
CPU_KEYS = ('openfhe_version', 'tower_execution', 'openfhe_openmp',
            'openfhe_nativeopt', 'openfhe_cxx_flags', 'benchmark_compiler')
GPU_KEYS = ('device', 'compute_major', 'compute_minor', 'device_bytes', 'driver_api', 'runtime_api')
LIMITATIONS = [
    'Sequential per-tower OpenFHE NativeVector baseline; not a tuned parallel CPU, DCRT or full CKKS comparison.',
    'Plan/table setup, input generation/reset and correctness checks are outside the timers.',
    'GPU public calls include transfers and host-facing validation; CPU operations work in host memory.',
    'CPU/device-event ratios exclude GPU transfers and host work; they are not full-call speedups.',
    'Two ordered passes expose drift; sample quantiles are not confidence intervals or independent machine repeats.',
    'The rental host may share CPU resources; affinity and visible cgroup limits do not prove exclusive access.',
]


def host_resources():
    """Record visible CPU allocation, rather than equating lscpu count with a lease."""
    result = {'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
              'thread_environment': {key: os.environ.get(key) for key in
                  ('OMP_NUM_THREADS', 'OMP_PROC_BIND', 'OMP_PLACES', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}}
    for name in ('cpu.max', 'cpuset.cpus.effective', 'memory.max'):
        path = Path('/sys/fs/cgroup') / name
        result[name] = path.read_text().strip() if path.is_file() else 'unavailable'
    return result


def anchor(records):
    # Reuse the archive analyzer's clean-source, exactness, sanitizer and raw-log
    # checks. Do not accept an unrelated CPU log or a simulation as a baseline.
    from analyze_gpu_batch import load_run
    return load_run(records / 'paired' / SCHEDULE, SCHEDULE)


def checked_result(raw, scope, reference):
    result = validate_jsonl(raw, expected_n=reference['n'], expected_towers=reference['towers'],
                            expected_bits=reference['moduli'][0].bit_length(), expected_timing=SCOPES[scope][2])
    workload = result['workload']
    if (workload.get('simulation') or
            any(workload.get(key) != reference[key] for key in INPUT_KEYS) or
            workload['warmups'] != WARMUPS or workload['samples'] != SAMPLES):
        raise ValueError('same-host workload, seed, parameters or counts differ')
    if scope == 'openfhe':
        if (any(key not in workload or not isinstance(workload[key], str) for key in CPU_KEYS) or
                workload['openfhe_version'] != '1.6.1' or workload['tower_execution'] != 'sequential' or
                not workload['benchmark_compiler']):
            raise ValueError('missing pinned sequential OpenFHE build metadata')
    elif (workload.get('transform_schedule') != SCHEDULE or
          any(workload.get(key) != reference.get(key) for key in GPU_KEYS)):
        raise ValueError('same-host GPU schedule or device differs')
    for stats in result['summaries'].values():
        if stats['median_ms'] <= 0:
            raise ValueError('positive medians required for same-host ratios')
    return result


def collect(batch):
    context, runs = anchor(batch.output)
    build = batch.build / SCHEDULE
    if context['source_commit'] != batch.report['source_commit']:
        raise ValueError('same-host source differs from native gate')
    binary_names = ('ntt_openfhe_bench', 'ntt_cuda_cli')
    binaries = {name: digest(build / name) for name in binary_names}
    if binaries['ntt_cuda_cli'] != context['binaries']['ntt_cuda_cli']:
        raise ValueError('same-host GPU binary differs from native measurements')
    record = dict(schema=1, status='RUNNING', context=context, binaries=binaries,
                  resources=host_resources(), order=list(ORDER), warmups=WARMUPS, samples=SAMPLES, runs=[])
    path = batch.output / 'same-host-comparison.json'
    if path.exists():
        raise FileExistsError('Use fresh same-host comparison records')
    atomic_json(path, record)
    try:
        batch.run('same-host-cpu-check', ['ctest', '--test-dir', build,
                  '-R', '^openfhe_benchmark_protocol$', '--no-tests=error', '--output-on-failure'])
        for n, k, bits in product(context['dimensions'], context['tower_counts'], context['prime_bits']):
            cell = f'n{n}-k{k}-b{bits}'
            reference = runs[f'benchmark-{cell}-gpu-public']['workload']
            vector = batch.output / 'paired' / SCHEDULE / vector_name(n, k, bits)
            vector_sha = digest(vector)
            for index, scope in enumerate(ORDER, 1):
                binary, command, _ = SCOPES[scope]
                name = f'same-host-{cell}-{index}-{scope}'
                if digest(vector) != vector_sha or digest(build / binary) != binaries[binary]:
                    raise ValueError('same-host input or executable changed during collection')
                raw = batch.run(name, [build / binary, *([command] if command else []), vector, WARMUPS, SAMPLES])
                checked_result(raw, scope, reference)
                if digest(vector) != vector_sha or digest(build / binary) != binaries[binary]:
                    raise ValueError('same-host input or executable changed during measurement')
                record['runs'].append(dict(n=n, towers=k, prime_bits=bits, order=index, scope=scope,
                    vector_sha256=vector_sha, log=name + '.log', sha256=digest(batch.output / (name + '.log'))))
                atomic_json(path, record)
        record['status'] = 'PASS'
    finally:
        if record['status'] != 'PASS':
            record['status'] = 'FAIL'
        atomic_json(path, record)
    batch.report['same_host_comparison'] = 'COLLECTED; revalidate raw logs during analysis'
    batch.save()


def analyze(records):
    """Refuse partial/mixed evidence and recompute every ratio from raw samples."""
    from analyze_gpu_batch import record_file
    context, baseline = anchor(records)
    record = json.loads((records / 'same-host-comparison.json').read_text())
    batch = json.loads((records / 'batch.json').read_text())
    if (record.get('schema') != 1 or record.get('status') != 'PASS' or
            record['context'] != context or record['order'] != list(ORDER) or
            record['warmups'] != WARMUPS or record['samples'] != SAMPLES or
            batch['source_commit'] != context['source_commit'] or
            not any(stage['name'] == 'same-host-cpu-check' and stage['status'] == 'PASS'
                    for stage in batch['stages']) or
            record['binaries'].get('ntt_cuda_cli') != context['binaries']['ntt_cuda_cli'] or
            set(record['binaries']) != {'ntt_cuda_cli', 'ntt_openfhe_bench'} or
            any(not isinstance(value, str) or len(value) != 64 for value in record['binaries'].values())):
        raise ValueError('same-host native gate, source, order or binary identity differs')
    expected = [(n, k, bits, index, scope)
                for n, k, bits in product(context['dimensions'], context['tower_counts'], context['prime_bits'])
                for index, scope in enumerate(ORDER, 1)]
    observed = [(run['n'], run['towers'], run['prime_bits'], run['order'], run['scope']) for run in record['runs']]
    if observed != expected:
        raise ValueError('incomplete or reordered same-host matrix')
    statuses = {stage['name']: stage['status'] for stage in batch['stages']}
    cpu_build = None
    results = {}
    for run in record['runs']:
        n, k, bits, scope = run['n'], run['towers'], run['prime_bits'], run['scope']
        cell = f'n{n}-k{k}-b{bits}'
        name = f"same-host-{cell}-{run['order']}-{scope}"
        if run['log'] != name + '.log' or statuses.get(name) != 'PASS':
            raise ValueError('missing or misidentified same-host measurement pass')
        path = record_file(records, run['log'])
        vector = records / 'paired' / SCHEDULE / vector_name(n, k, bits)
        if digest(path) != run['sha256'] or digest(vector) != run['vector_sha256']:
            raise ValueError('same-host log or parameter hash mismatch')
        result = checked_result(path.read_text(), scope, baseline[f'benchmark-{cell}-gpu-public']['workload'])
        if scope == 'openfhe':
            metadata = {key: result['workload'][key] for key in CPU_KEYS}
            if cpu_build is not None and cpu_build != metadata:
                raise ValueError('same-host CPU build metadata differs')
            cpu_build = metadata
        pass_number = 1 if run['order'] <= 3 else 2
        results[n, k, bits, pass_number, scope] = result['summaries']
    rows = []
    for n, k, bits in product(context['dimensions'], context['tower_counts'], context['prime_bits']):
        for pass_number in (1, 2):
            for operation, (cpu_op, gpu_op) in OPERATIONS.items():
                cpu = results[n, k, bits, pass_number, 'openfhe'][cpu_op]
                public = results[n, k, bits, pass_number, 'gpu-public'][gpu_op]
                events = results[n, k, bits, pass_number, 'events'][gpu_op]
                speedup = cpu['median_ms'] / public['median_ms']
                event_ratio = cpu['median_ms'] / events['median_ms']
                if not all(math.isfinite(value) and value > 0 for value in (speedup, event_ratio)):
                    raise ValueError('invalid same-host ratio')
                row = dict(n=n, towers=k, prime_bits=bits, pass_number=pass_number, operation=operation)
                for prefix, stats in (('cpu', cpu), ('gpu_public', public), ('gpu_event', events)):
                    row.update({prefix + '_' + key: stats[key] for key in ('median_ms', 'p5_ms', 'p95_ms')})
                row.update(cpu_over_gpu_public=speedup, cpu_over_gpu_event_excludes_transfers=event_ratio)
                rows.append(row)
    return dict(status='VALIDATED', source_commit=context['source_commit'],
                started_utc=batch.get('started_utc'), native_context=context,
                cpu_identity=context['cpu_identity'], gpu_identity=context['hardware_identity'],
                cpu_build=cpu_build, resources=record['resources'], binaries=record['binaries'],
                warmups=WARMUPS, samples_per_operation=SAMPLES, passes=2,
                ratio_definition='CPU median / GPU public-call median; above 1 favors GPU',
                evidence=dict(comparison_sha256=digest(records / 'same-host-comparison.json'),
                              native_report_sha256=digest(records / 'paired' / SCHEDULE / 'report.json'),
                              native_manifest_sha256=digest(records / 'paired' / SCHEDULE / 'benchmark-manifest.json')),
                limitations=LIMITATIONS, rows=rows)


def export(records, destination):
    result = analyze(records)
    atomic_json(destination / 'gpu-cpu-comparison.json', result)
    with (destination / 'gpu-cpu-comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result['rows'][0]))
        writer.writeheader()
        writer.writerows(result['rows'])
    lines = ['# Same-host CPU and GPU comparison', '',
             'Source: `' + result['source_commit'] + '`. CPU: ' + json.dumps(result['cpu_identity']) + '.', '',
             'GPU: ' + result['gpu_identity'].replace('\n', '; ') + '.', '',
             'CPU build: `' + json.dumps(result['cpu_build'], sort_keys=True) + '`.', '',
             f'Each pass uses {WARMUPS} warmups and {SAMPLES} samples per operation. '
             'Pass 1: CPU, GPU public call, device events. Pass 2 reverses that order.', '',
             'Speedup = CPU median / GPU public-call median; below 1 favors CPU. '
             'Device-event latencies and p5/p95 values are retained separately in CSV/JSON.', '',
             '| N | Towers | Prime bits | Pass | Operation | CPU median ms | GPU public median ms | Full-call ratio |',
             '|---:|---:|---:|---:|---|---:|---:|---:|']
    for row in result['rows']:
        lines.append('| {n} | {towers} | {prime_bits} | {pass_number} | {operation} | '
                     '{cpu_median_ms:.6f} | {gpu_public_median_ms:.6f} | {cpu_over_gpu_public:.3f}x |'.format(**row))
    lines += ['', 'Limits:', '', *('- ' + item for item in LIMITATIONS), '']
    (destination / 'gpu-cpu-comparison.md').write_text('\n'.join(lines))
    return result
