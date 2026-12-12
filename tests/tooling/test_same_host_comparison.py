"""Synthetic timing/control fixtures only; these tests are not GPU evidence."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from test_analyze_gpu_batch import fixture
from benchmark_batch import atomic_json, digest, vector_name
from benchmark_report import TIMING_OPERATIONS
from analyze_gpu_batch import export_analysis
import same_host_comparison as comparison


class FakeBatch:
    def __init__(self, root):
        self.output = root
        fixture(root)
        # Existing fixture keeps its fake executables next to each child record.
        self.build = root / 'paired'
        child = self.build / comparison.SCHEDULE
        for binary in (child / 'build').iterdir():
            (child / binary.name).write_bytes(binary.read_bytes())
        self.report = dict(source_commit='mock-source', same_host_cpu=True, stages=[])
        self.fail_at = None

    def save(self):
        atomic_json(self.output / 'batch.json', self.report)

    def run(self, name, command):
        if self.fail_at and self.fail_at in name:
            raise RuntimeError('injected CPU process failure')
        if name == 'same-host-cpu-check':
            raw = 'synthetic host protocol check, not native evidence'
        else:
            scope = name.split('-')[-1]
            if scope == 'public':
                scope = 'gpu-public'
            manifest = json.loads((self.output / 'paired' / comparison.SCHEDULE / 'benchmark-manifest.json').read_text())
            job = next(job for key, job in manifest['jobs'].items() if key.endswith('-gpu-public'))
            raw = (self.output / 'paired' / comparison.SCHEDULE / job['log']).read_text()
            workload = json.loads(raw.splitlines()[0])
            workload.update(warmups=comparison.WARMUPS, samples=comparison.SAMPLES,
                            timing={'openfhe': 'host_wall_openfhe_native',
                                    'gpu-public': 'host_wall_gpu_public_call',
                                    'events': 'cuda_event_resident_and_pinned_copy'}[scope])
            if scope == 'openfhe':
                workload.pop('transform_schedule')
                workload.update(openfhe_version='1.6.1', tower_execution='sequential',
                                openfhe_openmp='OFF', openfhe_nativeopt='OFF',
                                openfhe_cxx_flags='-O3', benchmark_compiler='fixture compiler')
            rows = [workload]
            for operation in sorted(TIMING_OPERATIONS[workload['timing']]):
                elapsed = (1 if operation == 'cpu_openfhe_pointwise' else 8) if scope == 'openfhe' else (2 if scope == 'gpu-public' else .5)
                for index in range(comparison.SAMPLES):
                    rows.append(dict(type='sample', operation=operation, iteration=index,
                                     milliseconds=elapsed * (.5 if index % 2 == 0 else 1.5)))
                rows.append(dict(type='summary', operation=operation, count=comparison.SAMPLES,
                                 median_ms=elapsed, mean_ms=elapsed, p5_ms=elapsed * .5, p95_ms=elapsed * 1.5))
            rows.append(dict(type='complete', operations=len(TIMING_OPERATIONS[workload['timing']])))
            raw = '\n'.join(map(json.dumps, rows))
        (self.output / (name + '.log')).write_text(raw)
        self.report['stages'].append(dict(name=name, status='PASS'))
        self.save()
        return raw


class SameHostTests(unittest.TestCase):
    def test_collect_and_export_use_public_denominator_and_keep_cpu_winners(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = FakeBatch(root)
            comparison.collect(batch)
            record = json.loads((root / 'same-host-comparison.json').read_text())
            self.assertEqual([run['scope'] for run in record['runs']], list(comparison.ORDER))
            result = comparison.analyze(root)
            self.assertEqual(len(result['rows']), 8)
            for row in result['rows']:
                self.assertEqual(row['cpu_over_gpu_public'], .5 if row['operation'] == 'pointwise' else 4)
                self.assertEqual(row['cpu_over_gpu_event_excludes_transfers'], 2 if row['operation'] == 'pointwise' else 16)
                self.assertEqual(row['gpu_public_p5_ms'], 1)
                self.assertEqual(row['gpu_public_p95_ms'], 3)
            exported = export_analysis(root, root / 'analysis')
            self.assertEqual(exported['same_host_cpu']['operation_rows'], 8)
            with (root / 'analysis/gpu-cpu-comparison.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 8)
            text = (root / 'analysis/gpu-cpu-comparison.md').read_text()
            self.assertIn('0.500x', text)
            self.assertIn('not full-call speedups', text)
            self.assertIn('fixture compiler', text)

    def test_cpu_failure_is_retained_and_cannot_export_a_partial_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = FakeBatch(root)
            batch.fail_at = '1-openfhe'
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                comparison.collect(batch)
            self.assertEqual(json.loads((root / 'same-host-comparison.json').read_text())['status'], 'FAIL')
            with self.assertRaises(ValueError):
                export_analysis(root, root / 'analysis')
            self.assertFalse((root / 'analysis').exists())

    def test_requested_but_absent_comparison_does_not_silently_succeed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = FakeBatch(root)
            batch.save()
            with self.assertRaises(FileNotFoundError):
                export_analysis(root, root / 'analysis')
            self.assertFalse((root / 'analysis').exists())

    def test_collector_rejects_gpu_binary_changed_after_native_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = FakeBatch(Path(directory))
            (batch.build / comparison.SCHEDULE / 'ntt_cuda_cli').write_text('another binary')
            with self.assertRaisesRegex(ValueError, 'binary differs'):
                comparison.collect(batch)

    def test_revalidate_rejects_mixed_or_damaged_records_even_with_rehashed_logs(self):
        mutations = ('source', 'order', 'missing', 'reuse', 'failed-stage', 'hash', 'path', 'vector', 'gate', 'seed',
                     'root', 'simulation', 'profile', 'scope', 'schedule', 'device', 'cpu-build', 'counts', 'summary', 'zero')
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                batch = FakeBatch(root)
                comparison.collect(batch)
                index = root / 'same-host-comparison.json'
                record = json.loads(index.read_text())
                if mutation == 'source':
                    record['context']['source_commit'] = 'another revision'
                elif mutation == 'order':
                    record['runs'].reverse()
                elif mutation == 'missing':
                    record['runs'].pop()
                elif mutation == 'reuse':
                    first, second = record['runs'][2:4]
                    (root / second['log']).unlink()
                    second.update(log=first['log'], sha256=first['sha256'])
                elif mutation == 'failed-stage':
                    batch.report['stages'][-1]['status'] = 'FAIL'
                    batch.save()
                elif mutation == 'hash':
                    (root / record['runs'][0]['log']).write_text('corrupt')
                elif mutation == 'path':
                    record['runs'][0]['log'] = '../outside.log'
                elif mutation == 'vector':
                    (root / 'paired' / comparison.SCHEDULE / vector_name(4096, 3, 30)).write_text('changed')
                elif mutation == 'gate':
                    batch.report['stages'] = []
                    batch.save()
                else:
                    run = record['runs'][1 if mutation in ('schedule', 'device') else 0]
                    path = root / run['log']
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    workload = rows[0]
                    if mutation == 'seed': workload['seed'] += 1
                    if mutation == 'root': workload['roots'][0] += 1
                    if mutation == 'simulation': workload['simulation'] = True
                    if mutation == 'profile': workload['profiled'] = True
                    if mutation == 'scope': workload['timing'] = 'host_wall_public_call'
                    if mutation == 'schedule': workload['transform_schedule'] = 'legacy_dif'
                    if mutation == 'device': workload['device'] = 'another GPU'
                    if mutation == 'cpu-build': workload['openfhe_version'] = '0.0.0'
                    if mutation == 'counts': workload['warmups'] = 1
                    if mutation == 'summary': rows[-2]['median_ms'] += 1
                    if mutation == 'zero':
                        for row in rows:
                            for key in ('milliseconds', 'mean_ms', 'median_ms', 'p5_ms', 'p95_ms'):
                                if key in row: row[key] = 0
                    path.write_text('\n'.join(map(json.dumps, rows)))
                    run['sha256'] = digest(path)
                atomic_json(index, record)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    comparison.analyze(root)


if __name__ == '__main__':
    unittest.main()
