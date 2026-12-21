"""Reproducible experiments for the MAPF_LR5_6 notebook.

Run: python experiment.py
Creates results.csv and plans.json in the current directory.
"""
import csv
import json
import random
from math import dist
from statistics import mean, median
from time import perf_counter

from mapf import Grid


def cases():
    rng = random.Random(44)
    for case_id in range(160):
        cells = rng.sample(range(12), 10)
        rows = [''.join('.' if i in cells else '#' for i in range(z, z + 4))
                for z in range(0, 12, 4)]
        yield case_id, Grid(rows, cells[:3], cells[3:6], 7)


def hv(points):
    """Integer-grid hypervolume for the fixed reference point (8, 22, 4)."""
    return sum(4 - min((r for a, b, r in points if a <= x and b <= y), default=4)
               for x in range(8) for y in range(22))


def igd(reference, front):
    """IGD using the notebook's fixed objective normalisation."""
    if not front:
        return ''
    def normalise(point):
        return [v / scale for v, scale in zip(point, (7, 21, 3))]
    return mean(min(dist(normalise(p), normalise(q)) for q in front) for p in reference)


def run():
    records, saved_plans = [], []
    for case_id, instance in cases():
        for multi in (False, True):
            lab = 6 if multi else 5
            methods = {
                'PP': lambda: instance.priority(multi),
                'B1': lambda: instance.joint(multi, width=1),
                'B8': lambda: instance.joint(multi, width=8),
                'DP': lambda: instance.joint(multi),
            }
            timings = {name: [] for name in methods}
            results = {}
            names = list(methods)
            for repetition in range(3):
                # Rotate execution order to reduce systematic timing bias.
                order = names[repetition:] + names[:repetition]
                for name in order:
                    start = perf_counter()
                    result = methods[name]()
                    timings[name].append(1000 * (perf_counter() - start))
                    if repetition and results[name] != result:
                        raise AssertionError(f'Non-deterministic result: {name}, case {case_id}, lab {lab}')
                    results[name] = result
            reference = results['DP']
            for name, front in results.items():
                for point, paths in front.items():
                    if instance.check(paths)[:len(point)] != point:
                        raise AssertionError(f'Objective mismatch: {name}, case {case_id}, lab {lab}')
                    if not any(all(x <= y for x, y in zip(ref_point, point))
                               for ref_point in reference):
                        raise AssertionError(f'Solution not dominated by exact reference: {name}, case {case_id}')
                saved_plans.append({
                    'case': case_id, 'lab': lab, 'method': name,
                    'rows': instance.rows, 'T': instance.T,
                    'starts': instance.s, 'goals': instance.g, 'base': instance.base,
                    'solutions': [{'score': score, 'paths': paths}
                                  for score, paths in sorted(front.items())]
                })
                records.append({
                    'case': case_id, 'lab': lab, 'method': name,
                    'feasible': int(bool(reference)), 'success': int(bool(front)),
                    'ms': median(timings[name]), 'points': len(front),
                    'M': min(front)[0] if front else '',
                    'optimal': int(bool(reference) and front.keys() == reference.keys()),
                    'HV_ratio': hv(front) / hv(reference) if multi and reference else '',
                    'IGD': igd(list(reference), list(front)) if multi and front else ''
                })
    if records:
        with open('results.csv', 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    with open('plans.json', 'w', encoding='utf-8') as file:
        json.dump(saved_plans, file, ensure_ascii=False)
    return records, saved_plans


def print_summary(records, lab):
    print(f'\nЛР{lab}:')
    print('Метод  Решено  Оптимум/фронт  Медиана, мс  Максимум, мс  HV/HV*     IGD')
    for method in ('PP', 'B1', 'B8', 'DP'):
        rows = [r for r in records if r['lab'] == lab and r['method'] == method and r['feasible']]
        successful = [r for r in rows if r['success']]
        if not rows:
            continue
        hv_mean = mean(r['HV_ratio'] for r in rows) if lab == 6 else None
        igd_mean = mean(r['IGD'] for r in successful if r['IGD'] != '') if lab == 6 and successful else None
        suffix = f'{hv_mean:8.2%} {igd_mean:8.5f}' if lab == 6 else ''
        print(f'{method:5} {len(successful):3}/{len(rows):3} {sum(r["optimal"] for r in rows):12} '
              f'{median(r["ms"] for r in rows):11.3f} {max(r["ms"] for r in rows):13.3f} {suffix}')


if __name__ == '__main__':
    experiment_records, _ = run()
    print_summary(experiment_records, 5)
    print_summary(experiment_records, 6)
    print('\nSaved results.csv and plans.json')
