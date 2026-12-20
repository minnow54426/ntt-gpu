import csv
from contextlib import closing
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import gpu_profile_probe as probe
from gpu_rental_batch import Batch


def raw_csv(kernel, metrics, values):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['ID', 'Process ID', 'Kernel Name', *metrics])
    writer.writerow(['', '', '', *['unit'] * len(metrics)])
    writer.writerow([0, 10, kernel, *values])
    return stream.getvalue()


def sqlite_trace(path, kernel, label):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER);
            INSERT INTO NVTX_EVENTS VALUES (1, 10, NULL, 2);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2, 9, 1);
        """)
        db.executemany('INSERT INTO StringIds VALUES (?, ?)', [(1, kernel), (2, label)])


def profile_stdout():
    from benchmark_report import RESIDENT_CHAIN_OPERATIONS
    rows = [dict(type='workload', schema=1, profiled=True, n=65536, towers=3,
                 seed=7492057, samples=2, warmups=1, timing='host_wall_resident_chain',
                 setup_included=False, input_policy='fixed_seed_reset_outside_timer',
                 transform_schedule='group_twiddle_ct',
                 moduli=[576460752308273153, 576460752315482113, 576460752319021057],
                 roots=[198324464087967084, 503101380146905654, 375260571340217685])]
    for op in sorted(RESIDENT_CHAIN_OPERATIONS):
        rows.extend(dict(type='sample', operation=op, iteration=i, milliseconds=1) for i in range(2))
        rows.append(dict(type='summary', operation=op, count=2, mean_ms=1, median_ms=1,
                         p5_ms=1, p95_ms=1))
    rows.append(dict(type='complete', operations=3))
    return '\n'.join(map(json.dumps, rows)) + '\n'


def measured_trace(path):
    sqlite_trace(path, probe.STRIDED_KERNEL, 'ntt.sample')
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL')
        for start in range(1, 61, 10):
            if start != 1:
                db.execute('INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, 2)', (start, start+9))
            for offset in (1, 5):
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1)',
                           (start+offset, start+offset+2))


class ProfileEvidenceTests(unittest.TestCase):
    def test_old_table_archive_keeps_reuse_without_inferring_root_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            name = 'device-table-reuse-group_twiddle_ct'
            (path / 'batch.json').write_text(json.dumps(dict(stages=[dict(name=name, status='PASS')])))
            (path / (name + '.log')).write_text(probe.REUSE_LINE + '\n')
            summary = probe.summarize(path)
            self.assertEqual(summary['reuse']['group_twiddle_ct'], 'PASS')
            self.assertEqual(set(summary['root_isolation'].values()), {'UNVERIFIED'})
            self.assertEqual(set(summary['idle_cache'].values()), {'UNVERIFIED'})
            self.assertEqual(set(summary['budget_reduction'].values()), {'UNVERIFIED'})

    def test_trace_requires_named_gpu_kernel_in_named_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite'
            sqlite_trace(path, probe.ACCESS_KERNEL, probe.ACCESS_RANGE)
            self.assertTrue(probe.trace_has_gpu_range(path))
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end = 11')
            self.assertFalse(probe.trace_has_gpu_range(path))
            self.assertFalse(probe.trace_has_gpu_range(path.with_name('missing.sqlite')))

    def test_kernel_sum_does_not_double_count_nested_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite'
            sqlite_trace(path, probe.STRIDED_KERNEL, 'ntt.sample')
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('INSERT INTO NVTX_EVENTS VALUES (0, 12, ?, NULL)', ('ntt.sample',))
                db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (12, 13, 1)')
            self.assertEqual(probe.trace_kernels(path, 'ntt.sample'),
                             {probe.STRIDED_KERNEL: dict(launches=1, summed_kernel_ns=7)})

    def test_profile_requires_correct_workload_and_completion(self):
        raw = profile_stdout()
        self.assertTrue(probe.completed_profile(raw))
        self.assertFalse(probe.completed_profile(raw.replace('198324464087967084', '0')))
        self.assertFalse(probe.completed_profile(raw.replace('7492057', '1')))
        self.assertFalse(probe.completed_profile(raw.splitlines()[0] + '\n' + raw.splitlines()[-1]))
        self.assertFalse(probe.completed_profile(raw.splitlines()[0]))
        self.assertFalse(probe.completed_profile(raw.replace('65536', '4096')))
        self.assertFalse(probe.completed_profile(raw.replace('"profiled"', '"simulation": true, "profiled"')))

    def test_raw_counters_require_all_finite_metrics_on_one_matching_launch(self):
        for bad in ('N/A', 'nan', 'inf', '-1', '1,,2', '1,0', '1e999'):
            raw = raw_csv(probe.ACCESS_KERNEL, probe.ACCESS_METRICS, ['1,204', 256, bad])
            self.assertEqual(probe.counter_launches(raw, probe.ACCESS_KERNEL, probe.ACCESS_METRICS), [])
        raw = raw_csv(probe.ACCESS_KERNEL, probe.ACCESS_METRICS, ['1,204', 256, 16])
        self.assertEqual(probe.counter_launches(raw, 'some_other_kernel', probe.ACCESS_METRICS), [])
        self.assertEqual(probe.counter_launches(raw, probe.ACCESS_KERNEL, probe.ACCESS_METRICS)[0]['metrics'],
                         dict(zip(probe.ACCESS_METRICS, [1204, 256, 16])))

    def test_exact_counter_kernel_identity(self):
        for name, expected in [('not_profile_probe', 0), ('profile_probe_backup()', 0),
                               ('void other(profile_probe)', 0),
                               ('void ntt::(anonymous namespace)::profile_probe(int *)', 1)]:
            raw = raw_csv(name, probe.ACCESS_METRICS, [10, 3, 1])
            self.assertEqual(len(probe.counter_launches(raw, probe.ACCESS_KERNEL, probe.ACCESS_METRICS)),
                             expected)

    def test_timeline_requires_two_forwards_per_measured_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trace.sqlite'
            measured_trace(path)
            self.assertTrue(probe.complete_timeline(path))
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=12,end=14 WHERE start=2')
            self.assertFalse(probe.complete_timeline(path))

    def test_impossible_resource_counts(self):
        for occupancy, registers in [(432, 30), (50, 0), (50, 1.5), (50, 256)]:
            raw = raw_csv(probe.STRIDED_KERNEL, probe.STRIDED_METRICS,
                          [1, 2, 3, 64, 8, occupancy, registers])
            self.assertEqual(probe.counter_launches(raw, probe.STRIDED_KERNEL, probe.STRIDED_METRICS), [])

    def test_long_form_counters_and_strided_ratio(self):
        text = 'ID,Process ID,Kernel Name,Metric Name,Metric Value\n' + '\n'.join(
            f'0,8,{probe.STRIDED_KERNEL},{name},{value}'
            for name, value in zip(probe.STRIDED_METRICS, [100, 256, 4096, 64, 8, 50, 30])
        )
        rows = probe.counter_launches(text, probe.STRIDED_KERNEL, probe.STRIDED_METRICS)
        self.assertEqual(rows[0]['global_load_sectors_per_request'], 8)
        self.assertEqual(rows[0]['coefficient_input_bytes'], 1572864)
        self.assertEqual(rows[0]['global_load_sectors_per_coefficient_input_byte'], 64 / 1572864)
        for sectors, requests in [(0, 8), (64.5, 8), (64, 8.5), (64, 0)]:
            raw = raw_csv(probe.STRIDED_KERNEL, probe.STRIDED_METRICS,
                          [100, 256, 4096, sectors, requests, 50, 30])
            self.assertFalse(probe.counter_launches(raw, probe.STRIDED_KERNEL, probe.STRIDED_METRICS))
        text = text.replace('0,8,', '1,8,', 1)
        self.assertEqual(probe.counter_launches(text, probe.STRIDED_KERNEL, probe.STRIDED_METRICS), [])


class FakeBatch:
    check_device_tables = Batch.check_device_tables

    def __init__(self, directory, *, blocked=False, access_only=False, omit_isolation_marker=False):
        self.output = directory / 'records'
        self.build = directory / 'build'
        self.args = SimpleNamespace(
            access_only=access_only, cuda_root=Path('/cuda'), openfhe_prefix=Path('/openfhe'),
            prepared_vectors=directory / 'prepared', jobs=2,
        )
        self.report = dict(source_commit='a'*40, target=dict(cuda_architecture='89'), stages=[],
                           gpu_execution='NOT_RUN')
        self.commands = {}
        self.blocked = blocked
        self.omit_isolation_marker = omit_isolation_marker

    def save(self):
        (self.output / 'batch.json').write_text(json.dumps(self.report))

    def preflight(self, *, collect_sanitizer):
        assert not collect_sanitizer
        return 'GPU-expected'

    def run(self, name, command, **kwargs):
        self.commands[name] = command
        result = ''
        status = 'PASS'
        if name in ('access-exact', 'access-trace'):
            result = 'PROFILE_PROBE_EXACT\n'
        elif name == 'access-trace-export':
            sqlite_trace(self.output / 'access-trace.sqlite', probe.ACCESS_KERNEL, probe.ACCESS_RANGE)
        elif name == 'strided-trace':
            result = profile_stdout()
        elif name == 'strided-trace-export':
            measured_trace(self.output / 'strided-trace.sqlite')
        elif name.endswith('-counters'):
            if self.blocked:
                status, result = 'FAIL', 'ERR_NVGPUCTRPERM\n'
            else:
                (self.output / (name + '.ncu-rep')).write_bytes(b'fake capture')
                result = profile_stdout() if name == 'strided-counters' else 'PROFILE_PROBE_EXACT\n'
        elif name == 'access-counters-csv':
            result = raw_csv(probe.ACCESS_KERNEL, probe.ACCESS_METRICS, [1, 2, 3])
        elif name == 'strided-counters-csv':
            result = raw_csv(probe.STRIDED_KERNEL, probe.STRIDED_METRICS, [1, 2, 3, 64, 8, 50, 30])
        elif name.startswith('device-table-reuse-'):
            result = probe.REUSE_LINE + '\n'
        elif name.startswith('device-table-root-isolation-') and not self.omit_isolation_marker:
            result = probe.ROOT_ISOLATION_LINE + '\n'
        elif name.startswith('device-table-idle-cache-'):
            result = probe.IDLE_CACHE_LINE + '\n'
        elif name.startswith('device-table-budget-reduction-'):
            result = probe.BUDGET_REDUCTION_LINE + '\n'
        (self.output / (name + '.log')).write_text(result)
        self.report['stages'].append(dict(name=name, status=status))
        self.save()
        return result if status == 'PASS' else None


class FocusedRunTests(unittest.TestCase):
    def test_permission_block_keeps_table_checks_and_archives(self):
        self.scenario(blocked=True, access_only=False)

    def test_confirmed_access_profiles_only_the_forward_strided_pass(self):
        self.scenario(blocked=False, access_only=False)

    def test_access_only_leaves_both_resident_builds_out_of_queue(self):
        self.scenario(blocked=False, access_only=True)

    def test_missing_isolation_marker_leaves_reuse_and_profile_results_intact(self):
        self.scenario(blocked=False, access_only=False, omit_isolation_marker=True)

    def scenario(self, *, blocked, access_only, omit_isolation_marker=False):
        with tempfile.TemporaryDirectory() as directory:
            batch = FakeBatch(Path(directory), blocked=blocked, access_only=access_only,
                              omit_isolation_marker=omit_isolation_marker)
            with patch.object(probe, 'check_vector', return_value=Path('/checked-vector')), \
                    patch.object(probe, 'vector_hashes', return_value={}), \
                    patch.object(probe, 'digest', return_value='input-hash'), \
                    patch('builtins.print'):
                archived = []
                self.assertEqual(probe.execute(batch, archived.append), 0)
            self.assertEqual(archived, [batch.output])
            summary = probe.summarize(batch.output)
            self.assertEqual(summary['trace'], 'CONFIRMED')
            self.assertEqual(summary['access']['status'], 'BLOCKED' if blocked else 'CONFIRMED')
            self.assertEqual(set(summary['reuse'].values()), {'UNVERIFIED'} if access_only else {'PASS'})
            expected_isolation = 'UNVERIFIED' if access_only else 'FAIL' if omit_isolation_marker else 'PASS'
            self.assertEqual(set(summary['root_isolation'].values()), {expected_isolation})
            self.assertEqual(set(summary['idle_cache'].values()), {'UNVERIFIED'} if access_only else {'PASS'})
            self.assertEqual(set(summary['budget_reduction'].values()),
                             {'UNVERIFIED'} if access_only else {'PASS'})
            self.assertEqual(list(batch.commands).count('strided-counters'), int(not blocked and not access_only))
            self.assertEqual(sum(name.startswith('configure-') for name in batch.commands), 0 if access_only else 2)
            if not blocked and not access_only:
                self.assertLess(list(batch.commands).index('access-counters'),
                                list(batch.commands).index('configure-group_twiddle_ct'))
                self.assertIn('forward_strided_group_kernel', batch.commands['strided-counters'])
                self.assertEqual(summary['strided']['launches'][0]['global_load_sectors_per_request'], 8)
                self.assertEqual(summary['timeline']['status'], 'CONFIRMED')
                self.assertEqual(batch.report['status'], 'FOCUSED_CHECKS_WITH_LIMITATIONS'
                                 if omit_isolation_marker else 'FOCUSED_CHECKS_RECORDED')
                # A different primitive root still passes the local root test.
                # Counter and trace runs must use the exact same parameters.
                path = batch.output / 'strided-counters.log'
                root = 198324464087967084
                alternate = pow(root, 3, 576460752308273153)
                path.write_text(path.read_text().replace(str(root), str(alternate)))
                self.assertTrue(probe.completed_profile(path.read_text()))
                self.assertEqual(probe.summarize(batch.output)['strided']['status'], 'UNVERIFIED')
            elif blocked:
                self.assertEqual(summary['timeline']['status'], 'UNVERIFIED')
                self.assertEqual(batch.report['status'], 'FOCUSED_CHECKS_WITH_LIMITATIONS')

    def test_access_requires_exact_results_and_one_launch(self):
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            batch = FakeBatch(Path(directory), access_only=True)
            probe.execute(batch, lambda _: None)
            for stage in ('access-exact', 'access-counters'):
                path = batch.output / (stage + '.log')
                path.write_text('missing marker')
                self.assertEqual(probe.summarize(batch.output)['access']['status'], 'UNVERIFIED')
                path.write_text('PROFILE_PROBE_EXACT\n')
            csv_path = batch.output / 'access-counters-csv.log'
            original = csv_path.read_text()
            for extra in ('1,10,profile_probe,1,2,3', '1,10,profile_probe,1,2,n/a'):
                csv_path.write_text(original + extra + '\n')
                self.assertEqual(probe.summarize(batch.output)['access']['status'], 'UNVERIFIED')

    def test_expected_revision(self):
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            batch = FakeBatch(Path(directory), access_only=True)
            probe.execute(batch, lambda _: None)
            for revision in ('a'*40, 'b'*40, 'a'*7):
                with patch.object(sys, 'argv', ['probe', str(batch.output), '--expected-commit', revision]):
                    if revision == batch.report['source_commit']:
                        probe.main()
                    else:
                        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as error:
                            probe.main()
                        self.assertEqual(error.exception.code, 2)

    def test_baseline_uses_exact_vector_and_identifies_separate_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = dict(name='RTX 4080 SUPER', compute_cap='8.9', uuid='A', driver='595')
            current = dict(previous, uuid='B', driver='596')
            (root / 'batch.json').write_text(json.dumps(dict(
                status='GPU_BATCH_PASSED_WITH_LIMITATIONS', source_commit='previous', device=previous)))
            context = dict(source_commit='previous', prepared_vector_sha256={
                probe.vector_name(*probe.PROFILE_CELL): 'vector-hash'})
            rows = [dict(n=65536, towers=3, prime_bits=60, operation='gpu_forward', timing=timing)
                    for timing in ('cuda_event_resident_and_pinned_copy', 'host_wall_gpu_public_call')]
            profile = probe.completed_profile(profile_stdout())
            folder = root / 'paired/group_twiddle_ct'
            folder.mkdir(parents=True)
            (folder / 'report.json').write_text(json.dumps({'benchmark_summaries': {
                'benchmark-n65536-k3-b60-chain': {'workload': profile}}}))
            focused = dict(device=current, source_commit='a'*40, vector_sha256='vector-hash',
                           profile_workload=profile,
                           trace='CONFIRMED', access=dict(status='CONFIRMED'),
                           strided=dict(status='CONFIRMED'), timeline=dict(status='CONFIRMED'))
            with patch('analyze_gpu_batch.analyze', return_value=({'group_twiddle_ct': context}, rows, [])):
                result = probe.compare_baseline(focused, root)
                self.assertTrue(result['ready_for_bottleneck_review'])
                self.assertEqual(result['baseline_forward_timings'], rows)
                for incomplete in [dict(trace='UNVERIFIED'), dict(access={'status': 'BLOCKED'}),
                                   dict(source_commit=None), dict(source_commit=123),
                                   dict(profile_workload=dict(profile, roots=[]))]:
                    self.assertFalse(probe.compare_baseline(dict(focused, **incomplete), root)
                                     ['ready_for_bottleneck_review'])
                for field in ('same_source', 'same_instance', 'same_driver'):
                    self.assertFalse(result[field])
                self.assertFalse(probe.compare_baseline(dict(focused, vector_sha256='wrong'), root)
                                 ['comparable_workload'])
                self.assertFalse(probe.compare_baseline(dict(focused, timeline={'status': 'UNVERIFIED'}), root)
                                 ['ready_for_bottleneck_review'])
