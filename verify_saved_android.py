"""Portable saved-output Android identity/arithmetic check; no device or inference."""
from pathlib import Path
import os as _package_os
from collections import Counter
import csv
import hashlib
import json
import math
import os


def long_path(path):
    value = os.path.abspath(os.fspath(path))
    if os.name == 'nt' and not value.startswith('\\\\?\\'):
        value = '\\\\?\\' + value
    return Path(value)


ROOT = long_path(Path(('\\\\?\\' if _package_os.name == 'nt' and not str(Path(__file__).resolve().parent).startswith('\\\\?\\') else '') + str(Path(__file__).resolve().parent)))
BASE = ROOT / '12_android_fidelity'
RECORDS = BASE / 'completed_records'
MODELS = ('efficientnet_lite0', 'mobilenetv3_large')
ARMS = ('fixed_tensor', 'raw_pipeline', 'raw_encoding_matched')
DOMAINS = ('APTOS', 'MESSIDOR2')
TOLERANCE = 2e-14


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path, delimiter=','):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def softmax(logits):
    maximum = max(logits)
    values = [math.exp(value - maximum) for value in logits]
    denominator = math.fsum(values)
    return [value / denominator for value in values]


def maximum_difference(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert (RECORDS / 'COMPLETE.txt').is_file(), 'Completed-run marker is required.'
    assert not (RECORDS / 'FAILED.txt').exists()
    environment = read_json(RECORDS / 'environment.json')
    config = read_json(RECORDS / 'runtime_config.json')
    previous = read_json(BASE / 'independent_records/independent_android_audit.json')
    assert previous['status'] == 'PASS'
    identities = previous['identities']
    assert sha(RECORDS / 'environment.json') == identities['environment_sha256']
    assert sha(RECORDS / 'runtime_config.json') == identities['runtime_config_sha256']
    assert sha(RECORDS / 'manifest.tsv') == environment['input_manifest_sha256'] == identities['manifest_sha256']
    assert environment['APK_sha256'] == identities['APK_sha256']
    assert environment['N_images'] == 218
    frozen_file = ROOT / '07_statistics/results_executed_20261016/frozen_thresholds_20261016.json'
    assert sha(frozen_file) == identities['frozen_thresholds_sha256']
    frozen = read_json(frozen_file)['thresholds']
    manifest_rows = read_csv(RECORDS / 'manifest.tsv', '\t')
    manifest = {(r['dataset'], r['image_id']): r for r in manifest_rows}
    assert len(manifest_rows) == len(manifest) == 218
    assert Counter(r['dataset'] for r in manifest_rows) == {'APTOS': 108, 'MESSIDOR2': 110}
    portable_members = read_csv(ROOT / '10_offline_fidelity/reproduction/android_inputs.csv')
    assert {(r['dataset'], r['image_id']) for r in portable_members} == set(manifest)

    fixed_summary = []
    arm_summary = []
    observed_total = 0
    maximum_softmax_error = 0.0
    for model in MODELS:
        spec = config[model]
        assert spec['thresholds'] == frozen[model]
        assert spec['frozen_thresholds_sha256'] == sha(frozen_file)
        desktop_file = ROOT / '10_offline_fidelity/completed_csv' / (model + '_paired.csv')
        assert sha(desktop_file) == identities['reference_csv_sha256'][model]
        desktop = {(r['dataset'], r['image_id']): r for r in read_csv(desktop_file)}
        jsonl = RECORDS / (model + '_paired_android.jsonl')
        assert sha(jsonl) == identities['android_jsonl_sha256'][model]
        rows = [json.loads(line) for line in jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
        indexed = {(r['dataset'], r['image_id'], r['arm']): r for r in rows}
        expected = {(domain, image_id, arm) for domain, image_id in manifest for arm in ARMS}
        assert len(rows) == len(indexed) == 654 and set(indexed) == expected
        observed_total += len(rows)
        for row in rows:
            identity = row['dataset'], row['image_id']
            member = manifest[identity]
            assert row['model'] == model and row['model_sha256'] == spec['sha256']
            assert int(row['label']) == int(member['label'])
            assert row['raw_sha256'] == member['raw_sha256']
            assert row['reference_tensor_sha256'] == member['tensor_sha256']
            assert row['selection_reason'] == member['selection_reason']
            logits, probabilities = row['logits'], row['probabilities']
            assert len(logits) == len(probabilities) == 5
            assert all(math.isfinite(x) for x in logits + probabilities)
            reconstructed = softmax(logits)
            error = maximum_difference(reconstructed, probabilities)
            maximum_softmax_error = max(maximum_softmax_error, error)
            assert error <= TOLERANCE and abs(math.fsum(probabilities) - 1) <= TOLERANCE
            assert all(0 <= value <= 1 for value in probabilities)
            assert row['top1'] == max(range(5), key=logits.__getitem__)
            risk = math.fsum(probabilities[2:])
            assert abs(row['referable_risk'] - risk) <= TOLERANCE
            assert set(row['decisions']) == set(spec['thresholds'])
            for rule, threshold in spec['thresholds'].items():
                decision = row['decisions'][rule]
                assert decision['threshold'] == threshold
                assert isinstance(decision['positive'], bool)
                # No numerical tolerance is used to move a decision boundary.
                assert decision['positive'] == (row['referable_risk'] >= threshold)
                assert abs(decision['margin'] - (row['referable_risk'] - threshold)) <= TOLERANCE
            if row['arm'] == 'fixed_tensor':
                assert row['input_tensor_sha256'] == member['tensor_sha256'] == desktop[identity]['input_tensor_sha256']
                assert row['max_abs_input_diff_vs_retained_tensor'] == 0
                assert row['mean_abs_input_diff_vs_retained_tensor'] == 0
        for domain in DOMAINS:
            fixed = [r for r in rows if r['dataset'] == domain and r['arm'] == 'fixed_tensor']
            comparisons = []
            for row in fixed:
                reference = desktop[(domain, row['image_id'])]
                probabilities = [float(reference['tflite_prob_' + str(k)]) for k in range(5)]
                logits = [float(reference['tflite_logit_' + str(k)]) for k in range(5)]
                decisions = {}
                for rule, threshold in spec['thresholds'].items():
                    old = bool(int(reference[rule + '_tflite_decision']))
                    assert old == (float(reference['tflite_risk']) >= threshold)
                    decisions[rule] = int(row['decisions'][rule]['positive'] == old)
                comparisons.append({
                    'top1': int(row['top1'] == int(reference['tflite_top1'])),
                    'logit_difference': maximum_difference(row['logits'], logits),
                    'probability_difference': maximum_difference(row['probabilities'], probabilities),
                    'decisions': decisions,
                })
            summary = {
                'model': model, 'dataset': domain, 'N': len(fixed),
                'top1_agree_N': sum(r['top1'] for r in comparisons),
                'maximum_absolute_logit_difference': max(r['logit_difference'] for r in comparisons),
                'maximum_absolute_probability_difference': max(r['probability_difference'] for r in comparisons),
            }
            agreement = {rule: sum(r['decisions'][rule] for r in comparisons) for rule in spec['thresholds']}
            reference_summary = previous['models'][model]['fixed_tensor_vs_desktop_litert'][domain]
            assert summary['N'] == reference_summary['N']
            assert summary['top1_agree_N'] == reference_summary['top1_agree_N']
            assert abs(summary['maximum_absolute_logit_difference'] - reference_summary['maximum_absolute_logit_difference']) <= TOLERANCE
            assert abs(summary['maximum_absolute_probability_difference'] - reference_summary['maximum_absolute_probability_difference']) <= TOLERANCE
            assert agreement == reference_summary['decision_agreement_N']
            summary.update({rule + '_agreement_N': count for rule, count in agreement.items()})
            fixed_summary.append(summary)
            for arm in ARMS[1:]:
                selected = [r for r in rows if r['dataset'] == domain and r['arm'] == arm]
                paired = [(r, indexed[(domain, r['image_id'], 'fixed_tensor')]) for r in selected]
                changes = {rule: sum(a['decisions'][rule]['positive'] != b['decisions'][rule]['positive'] for a, b in paired) for rule in spec['thresholds']}
                summary = {
                    'model': model, 'dataset': domain, 'arm': arm, 'N': len(paired),
                    'identical_tensor_N': sum(a['input_tensor_sha256'] == b['input_tensor_sha256'] for a, b in paired),
                    'top1_changed_N': sum(a['top1'] != b['top1'] for a, b in paired),
                    'maximum_absolute_probability_difference': max(maximum_difference(a['probabilities'], b['probabilities']) for a, b in paired),
                }
                reference_summary = previous['models'][model]['arm_vs_fixed_tensor'][domain + '/' + arm]
                for key in ('N', 'identical_tensor_N', 'top1_changed_N'):
                    assert summary[key] == reference_summary[key]
                assert abs(summary['maximum_absolute_probability_difference'] - reference_summary['maximum_absolute_probability_difference']) <= TOLERANCE
                assert changes == reference_summary['decision_change_N']
                summary.update({rule + '_changed_N': count for rule, count in changes.items()})
                arm_summary.append(summary)
    assert observed_total == 1308
    output = BASE / 'recomputed'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'fixed_tensor_vs_desktop_litert.csv', fixed_summary)
    write_csv(output / 'raw_arms_vs_fixed_tensor.csv', arm_summary)
    result = {
        'status': 'PASS', 'scope': 'Saved-output identity, coverage and arithmetic only; no inference or device execution.',
        'records': observed_total, 'models': 2, 'images_per_model': 218, 'arms': list(ARMS),
        'arithmetic_absolute_tolerance': TOLERANCE,
        'decision_rule': 'risk >= exact frozen threshold, with no boundary tolerance',
        'maximum_softmax_reconstruction_error': maximum_softmax_error,
        'fixed_tensor_vs_desktop_litert': fixed_summary,
        'raw_arms_vs_fixed_tensor': arm_summary,
        'independent_record_summaries_reproduced': True,
        'interpretation': 'PASS verifies saved records; real runtime or input-arm disagreements are retained as experimental findings and are not check failures. No raw images, weights or APK were executed. Debug timings are not performance benchmarks.'
    }
    (output / 'saved_android_check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'records': observed_total, 'fixed_tensor_top1_agreements': sum(r['top1_agree_N'] for r in fixed_summary), 'fixed_tensor_comparisons': sum(r['N'] for r in fixed_summary), 'independent_summaries_reproduced': True}))


if __name__ == '__main__':
    main()
