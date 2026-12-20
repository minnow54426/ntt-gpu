#!/usr/bin/env python3
"""Run the focused CUDA queue and validate its evidence without a GPU."""
import argparse
from contextlib import closing
import csv
import json
import math
import os
import re
from pathlib import Path
import sqlite3
import subprocess

from benchmark_report import validate_jsonl
from benchmark_batch import atomic_json, check_vector, digest, vector_hashes, vector_name
from gpu_session import NTT_SCHEDULES, ROOT

ACCESS_KERNEL = 'profile_probe'
ACCESS_RANGE = 'ntt-p2-profile-access'
STRIDED_KERNEL = 'forward_strided_group_kernel'
PROFILE_CELL = (65536, 3, 60)
ACCESS_METRICS = ('sm__cycles_active.avg', 'lts__t_sectors.sum', 'dram__bytes.sum')
STRIDED_METRICS = ACCESS_METRICS + (
    'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
    'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum',
    'sm__warps_active.avg.pct_of_peak_sustained_active',
    'launch__registers_per_thread',
)
REUSE_LINE = ('RESIDENT CUDA TABLE REUSE allocations=4 copies=4 copy_bytes=65568 '
              'uploads=1 frees_after_uploader=0 final_frees=4')
ROOT_ISOLATION_LINE = 'RESIDENT CUDA DISTINCT ROOTS uploads=2 frees_after_first_close=4 final_frees=8'
IDLE_CACHE_LINE = 'RESIDENT CUDA IDLE CACHE uploads=3 evicted_frees=4 final_frees=12'
BUDGET_REDUCTION_LINE = 'RESIDENT CUDA BUDGET REDUCTION uploads=3 evicted_frees=8 final_frees=12'
TABLE_CHECK_MARKERS = {
    'reuse': REUSE_LINE,
    'root_isolation': ROOT_ISOLATION_LINE,
    'idle_cache': IDLE_CACHE_LINE,
    'budget_reduction': BUDGET_REDUCTION_LINE,
}


def trace_kernels(database, range_name):
    if not database.is_file():
        return {}
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            return {name: dict(launches=count, summed_kernel_ns=elapsed)
                    for name, count, elapsed in db.execute("""
                SELECT name.value, COUNT(*), SUM(kernel.end - kernel.start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
                JOIN StringIds AS name ON name.id = kernel.shortName
                WHERE kernel.end > kernel.start AND EXISTS (
                    SELECT 1 FROM NVTX_EVENTS AS range
                    LEFT JOIN StringIds AS text ON text.id = range.textId
                    WHERE range.start <= kernel.start AND kernel.end <= range.end
                          AND COALESCE(range.text, text.value) = ?
                )
                GROUP BY name.value
                """, (range_name,))}
    except sqlite3.Error:
        return {}


def trace_has_gpu_range(database):
    return ACCESS_KERNEL in trace_kernels(database, ACCESS_RANGE)


def valid_revision(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{40}', value))


def completed_profile(text):
    """Validate the three instrumented operations separately from benchmark data."""
    try:
        rows = [json.loads(line) for line in text.splitlines() if line.lstrip().startswith('{')]
        if not rows or not isinstance(rows[0], dict) or rows[0].pop('profiled', None) is not True:
            return None
        n, towers, bits = PROFILE_CELL
        data = validate_jsonl('\n'.join(map(json.dumps, rows)), bits, n, towers,
                              'host_wall_resident_chain')['workload']
        if (data.get('simulation', False) is not False or data.get('seed') != 7492057 or
                data.get('transform_schedule') != 'group_twiddle_ct' or
                (data['warmups'], data['samples']) != (1, 2) or
                len(set(data['moduli'])) != towers or
                any(q % (2*n) != 1 or root >= q or pow(root, n, q) != q-1
                    for q, root in zip(data['moduli'], data['roots']))):
            return None
        return {key: data[key] for key in ('n', 'towers', 'seed', 'moduli', 'roots', 'transform_schedule')}
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return None


def complete_timeline(database):
    # Each of three chain operations has two measured samples. Each sample
    # transforms both input polynomials, once each in the strided pass.
    kernels = trace_kernels(database, 'ntt.sample')
    if kernels.get(STRIDED_KERNEL, {}).get('launches') != 12:
        return {}
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            windows = list(db.execute("""
                SELECT r.start, r.end, (
                    SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN StringIds name ON name.id = k.shortName
                    WHERE name.value = ? AND r.start <= k.start
                          AND k.end <= r.end AND k.start < k.end)
                FROM NVTX_EVENTS r LEFT JOIN StringIds s ON s.id = r.textId
                WHERE COALESCE(r.text, s.value) = 'ntt.sample'
                ORDER BY r.start
            """, (STRIDED_KERNEL,)))
    except sqlite3.Error:
        return {}
    if (len(windows) != 6 or any(count != 2 for _, _, count in windows)
            or any(a[1] > b[0] for a, b in zip(windows, windows[1:]))):
        return {}
    return kernels


def counter_launches(text, kernel, metrics):
    """Accept complete finite counters on individual matching launches."""
    # NCU can include the return type, namespace and argument list.
    name_pattern = re.compile(
        r'(?:void\s+)?(?:(?:\w+|\(anonymous namespace\)|<unnamed>)::)*'
        + re.escape(kernel) + r'(?:\s*\(.*\))?')
    def parse_number(raw):
        raw = raw.strip()
        if not re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[Ee][+-]?\d+)?', raw):
            raise ValueError('invalid numeric counter')
        return float(raw.replace(',', ''))

    launches = {}
    header = None
    for fields in csv.reader(text.splitlines()):
        if 'ID' in fields and 'Kernel Name' in fields:
            header = fields
            continue
        if header is None or len(fields) != len(header):
            continue
        row = dict(zip(header, fields))
        if not row['ID'].isdigit() or not name_pattern.fullmatch(row['Kernel Name'].strip()):
            continue
        key = tuple(row.get(name, '') for name in ('Process ID', 'ID', 'Kernel Name'))
        values = launches.setdefault(key, {})
        if 'Metric Name' in row:
            values[row['Metric Name']] = row.get('Metric Value', '')
        else:
            values.update(row)
    # Both captures request one launch. Reject mixed exports even when
    # only one of their matching launches has a complete set of counters.
    if len(launches) != 1:
        return []
    result = []
    for (_, launch_id, name), values in launches.items():
        try:
            numbers = {metric: parse_number(values[metric]) for metric in metrics}
        except (KeyError, ValueError):
            continue
        if (all(math.isfinite(value) and value >= 0 for value in numbers.values()) and
                numbers[ACCESS_METRICS[0]] > 0 and
                (metrics != STRIDED_METRICS or numbers[STRIDED_METRICS[4]] > 0)):
            record = dict(launch=launch_id, kernel=name, metrics=numbers)
            if metrics == STRIDED_METRICS:
                registers = numbers['launch__registers_per_thread']
                if (numbers[STRIDED_METRICS[5]] > 100 or
                        not registers.is_integer() or not 1 <= registers <= 255):
                    continue
                sectors, requests = (numbers[key] for key in STRIDED_METRICS[3:5])
                if not sectors or not sectors.is_integer() or not requests.is_integer():
                    continue
                # One forward_strided_group_kernel reads each uint64_t coefficient
                # once. The sector counter also covers twiddle and modulus loads.
                n, towers, _ = PROFILE_CELL
                coefficient_bytes = n * towers * 8
                record.update(
                    global_load_sectors_per_request=sectors / requests,
                    coefficient_input_bytes=coefficient_bytes,
                    global_load_sectors_per_coefficient_input_byte=sectors / coefficient_bytes,
                )
            result.append(record)
    return result


def summarize(directory):
    report = json.loads((directory / 'batch.json').read_text())
    outcomes = {stage['name']: stage['status'] for stage in report['stages']}

    def log(name):
        path = directory / (name + '.log')
        return path.read_text() if path.is_file() else ''

    trace_workload = completed_profile(log('strided-trace'))
    counter_workload = completed_profile(log('strided-counters'))

    def counters(name, kernel, metrics):
        if 'ERR_NVGPUCTRPERM' in log(name):
            return dict(status='BLOCKED', launches=[])
        launches = []
        capture = directory / (name + '.ncu-rep')
        if name == 'access-counters':
            complete = (outcomes.get('access-exact') == 'PASS' and
                        all('PROFILE_PROBE_EXACT' in log(stage).splitlines()
                            for stage in ('access-exact', name)))
        else:
            complete = counter_workload and counter_workload == trace_workload
        if (complete and outcomes.get(name) == outcomes.get(name + '-csv') == 'PASS' and
                capture.is_file() and capture.stat().st_size):
            launches = counter_launches(log(name + '-csv'), kernel, metrics)
        return dict(status='CONFIRMED' if launches else 'UNVERIFIED', launches=launches)

    trace = (outcomes.get('access-trace') == outcomes.get('access-trace-export') == 'PASS' and
             'PROFILE_PROBE_EXACT' in log('access-trace').splitlines() and
             trace_has_gpu_range(directory / 'access-trace.sqlite'))
    timeline = {}
    if (outcomes.get('strided-trace') == outcomes.get('strided-trace-export') == 'PASS' and
            trace_workload):
        timeline = complete_timeline(directory / 'strided-trace.sqlite')

    def table_check(name, expected_line):
        exit_status = outcomes.get(name)
        if exit_status is None:
            return 'UNVERIFIED'
        return 'PASS' if exit_status == 'PASS' and expected_line in log(name).splitlines() else 'FAIL'

    table_checks = {
        name: {schedule: table_check(f"device-table-{name.replace('_', '-')}-{schedule}", marker)
               for schedule in NTT_SCHEDULES}
        for name, marker in TABLE_CHECK_MARKERS.items()
    }
    return dict(source_commit=report.get('source_commit'), device=report.get('device'),
                vector_sha256=report.get('vector_sha256'),
                profile_workload=trace_workload if trace_workload == counter_workload else None,
                trace='CONFIRMED' if trace else 'UNVERIFIED',
                access=counters('access-counters', ACCESS_KERNEL, ACCESS_METRICS),
                strided=counters('strided-counters', STRIDED_KERNEL, STRIDED_METRICS),
                timeline=dict(status='CONFIRMED' if STRIDED_KERNEL in timeline else 'UNVERIFIED',
                              kernels=timeline),
                **table_checks)


def compare_baseline(focused, baseline):
    from analyze_gpu_batch import analyze

    baseline_report = json.loads((baseline / 'batch.json').read_text())
    contexts, rows, _ = analyze(baseline)
    context = contexts['group_twiddle_ct']
    if (baseline_report.get('status') not in ('GPU_BATCH_PASSED', 'GPU_BATCH_PASSED_WITH_LIMITATIONS') or
            baseline_report.get('source_commit') != context['source_commit']):
        raise ValueError('Baseline batch does not match its validated paired recordings')
    n, towers, bits = PROFILE_CELL
    expected_hash = context['prepared_vector_sha256'].get(vector_name(n, towers, bits))
    current, previous = focused.get('device') or {}, baseline_report.get('device') or {}
    same_gpu_model = bool(previous.get('name') and previous.get('compute_cap') and
                          all(current.get(field) == previous[field] for field in ('name', 'compute_cap')))
    same_vector = bool(expected_hash and focused.get('vector_sha256') == expected_hash)
    scopes = {'cuda_event_resident_and_pinned_copy', 'host_wall_gpu_public_call'}
    relevant = [row for row in rows if row['operation'] == 'gpu_forward' and
                row['timing'] in scopes and
                (row['n'], row['towers'], row['prime_bits']) == PROFILE_CELL]
    # analyze() has already revalidated the archived benchmark summaries
    # against the raw measurements, including the parameter arrays.
    report = json.loads((baseline / 'paired/group_twiddle_ct/report.json').read_text())
    job = f'benchmark-n{n}-k{towers}-b{bits}-chain'
    reference = report['benchmark_summaries'].get(job, {}).get('workload', {})
    keys = ('n', 'towers', 'seed', 'moduli', 'roots', 'transform_schedule')
    same_parameters = bool(reference and focused.get('profile_workload') ==
                           {key: reference.get(key) for key in keys})
    comparable = same_gpu_model and same_vector and same_parameters and {row['timing'] for row in relevant} == scopes
    return dict(
        comparable_workload=comparable, same_profile_parameters=same_parameters,
        same_source=context['source_commit'] == focused.get('source_commit'),
        same_instance=bool(previous.get('uuid') and current.get('uuid') == previous['uuid']),
        same_driver=bool(previous.get('driver') and current.get('driver') == previous['driver']),
        same_gpu_model=same_gpu_model, same_prepared_vector=same_vector,
        baseline_source_commit=context['source_commit'], baseline_device=previous,
        baseline_forward_timings=relevant if comparable else [],
        ready_for_bottleneck_review=bool(
            comparable and
            valid_revision(focused.get('source_commit')) and
            focused.get('trace') == 'CONFIRMED' and
            focused.get('access', {}).get('status') == 'CONFIRMED' and
            focused['strided']['status'] == focused['timeline']['status'] == 'CONFIRMED'),
    )


def capture_counters(batch, name, kernel, metrics, workload, selectors=()):
    base = batch.output / name
    if batch.run(name, ['ncu', '--kernel-name-base', 'function', '--kernel-name',
                        kernel, '--launch-count', '1',
                        '--metrics', ','.join(metrics), *selectors, '--export', base, *workload],
                 optional=True, limit=120) is not None:
        batch.run(name + '-csv', ['ncu', '--import', base.with_suffix('.ncu-rep'),
                                  '--page', 'raw', '--csv', '--print-units', 'base'],
                  optional=True, limit=30)


def capture_trace(batch, name, workload):
    base = batch.output / name
    if batch.run(name, ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none',
                        '--cpuctxsw=none', '--output', base, *workload],
                 optional=True, limit=60) is not None:
        batch.run(name + '-export', ['nsys', 'export', '--type', 'sqlite', '--output',
                                    base.with_suffix('.sqlite'), base.with_suffix('.nsys-rep')],
                  optional=True, limit=30)


def check_access(batch):
    for tool in ('nsys', 'ncu'):
        batch.run(tool + '-version', [tool, '--version'], optional=True, limit=15)
    nvcc = batch.args.cuda_root.resolve() / 'bin/nvcc'
    batch.run('nvcc-version', [nvcc, '--version'], limit=15)
    probe = batch.build / 'profile-access'
    batch.build.mkdir(parents=True)
    batch.run('build-access-probe', [nvcc, '-arch=sm_' + batch.report['target']['cuda_architecture'],
                                    '-O2', '-I', ROOT / 'third_party/nvtx/include',
                                    ROOT / 'tests/cuda/profile_access.cu', '-o', probe], limit=60)
    if 'PROFILE_PROBE_EXACT' not in batch.run('access-exact', [probe], limit=30).splitlines():
        raise RuntimeError('CUDA access probe produced no exactness result')
    capture_trace(batch, 'access-trace', [probe])
    capture_counters(batch, 'access-counters', ACCESS_KERNEL, ACCESS_METRICS, [probe])


def build_and_check_tables(batch, profile_strided):
    architecture = batch.report['target']['cuda_architecture']
    for schedule, legacy in NTT_SCHEDULES.items():
        directory = batch.build / schedule
        targets = ['ntt_resident_cuda_tests']
        if profile_strided and schedule == 'group_twiddle_ct':
            targets.append('ntt_resident_profile')
        configured = batch.run('configure-' + schedule, [
            'cmake', '-S', ROOT, '-B', directory, '-DCMAKE_BUILD_TYPE=Release',
            '-DNTT_ENABLE_OPENFHE_COMPAT=ON', '-DNTT_REQUIRE_CUDA=ON',
            '-DNTT_CUDA_LEGACY_BUTTERFLY=' + legacy,
            '-DCMAKE_CUDA_ARCHITECTURES=' + architecture,
            '-DCMAKE_PREFIX_PATH=' + str(batch.args.openfhe_prefix.resolve()),
            '-DCMAKE_CUDA_COMPILER=' + str(batch.args.cuda_root.resolve() / 'bin/nvcc'),
        ], optional=True)
        if configured is not None:
            batch.run('build-' + schedule, ['cmake', '--build', directory, '--parallel',
                                             batch.args.jobs, '--target', *targets], optional=True)
    batch.check_device_tables()


def execute(batch, archive):
    batch.output.mkdir(parents=True, exist_ok=False)
    batch.report.pop('collector_command', None)
    batch.report.pop('collector_arguments', None)
    batch.report['tasks'] = ['Verify CUDA/NVTX tracing and numeric SM/L2/DRAM counter access']
    if not batch.args.access_only:
        batch.report['tasks'].extend(['Check table reuse, root isolation, idle eviction and budget reduction',
                                      'Capture strided NTT counters when access is confirmed'])
    batch.report['mode'] = 'access-only' if batch.args.access_only else 'focused'
    batch.report['timing_scopes'] = 'No baseline timing matrix in this run'
    batch.save()
    previous_device = os.environ.get('CUDA_VISIBLE_DEVICES')
    code = 0
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = batch.preflight(collect_sanitizer=False)
        check_access(batch)
        batch.report['gpu_execution'] = 'NATIVE_PROBE_EXACT'
        access = summarize(batch.output)['access']['status']
        if not batch.args.access_only:
            batch.run('cmake-version', ['cmake', '--version'], limit=15)
            build_and_check_tables(batch, access == 'CONFIRMED')
            if access == 'CONFIRMED':
                prepared = batch.args.prepared_vectors.resolve()
                vector = check_vector(prepared, vector_hashes(prepared), *PROFILE_CELL)
                batch.report['vector_sha256'] = digest(vector)
                profile = batch.build / 'group_twiddle_ct/ntt_resident_profile'
                workload = [profile, vector, '1', '2']
                capture_trace(batch, 'strided-trace', workload)
                capture_counters(batch, 'strided-counters', STRIDED_KERNEL, STRIDED_METRICS,
                                 workload,
                                 ['--nvtx', '--nvtx-include', 'ntt-gpu@ntt.sample/',
                                  '--section', 'LaunchStats', '--section', 'Occupancy',
                                  '--section', 'MemoryWorkloadAnalysis_Tables'])
        batch.report['status'] = 'FOCUSED_CHECKS_RECORDED'
    except KeyboardInterrupt:
        batch.report.update(status='INTERRUPTED', error='Partial evidence retained')
        code = 130
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        batch.report.update(status='FAIL', error=str(error))
        code = 1
    finally:
        if previous_device is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = previous_device
        batch.save()
        summary = summarize(batch.output)
        table_checks_passed = all(status == 'PASS' for name in TABLE_CHECK_MARKERS
                                  for status in summary[name].values())
        if batch.report['status'] == 'FOCUSED_CHECKS_RECORDED' and (
                not valid_revision(summary.get('source_commit')) or
                summary['trace'] != 'CONFIRMED' or summary['access']['status'] != 'CONFIRMED' or
                (not batch.args.access_only and (summary['strided']['status'] != 'CONFIRMED' or
                                                 summary['timeline']['status'] != 'CONFIRMED' or
                                                 not table_checks_passed))):
            batch.report['status'] = 'FOCUSED_CHECKS_WITH_LIMITATIONS'
            batch.save()
        atomic_json(batch.output / 'focused-summary.json', summary)
        archive(batch.output)
    print(json.dumps(summary, indent=2))
    return code


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('records', type=Path)
    cli.add_argument('--baseline', type=Path, help='Verified extracted full-batch records')
    cli.add_argument('--expected-commit', help='Full source SHA from the prepared handoff')
    args = cli.parse_args()
    evidence = summarize(args.records)
    if args.expected_commit is not None and (
            not valid_revision(args.expected_commit) or args.expected_commit != evidence['source_commit']):
        cli.error('Expected a full commit SHA matching the recorded source revision')
    if args.baseline:
        evidence['baseline_comparison'] = compare_baseline(evidence, args.baseline)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
