from __future__ import annotations

import unittest

from pyscf_agent.result_quality import evaluate_quality_checks


def _check(check_id, category, observed, operator, **contract):
    return {
        'id': check_id,
        'category': category,
        'observed': observed,
        'operator': operator,
        'required': True,
        'source': 'test.result',
        **contract,
    }


class ResultQualityTests(unittest.TestCase):
    def test_equal_rejects_missing_or_incompatible_operands(self):
        invalid_pairs = (
            (None, None), (None, True), (True, None), (True, 1), (0, False),
            (1, '1'), ('true', True), ({}, {}), ([], []), ([True], [1]),
            (float('nan'), float('nan')), (float('inf'), float('inf')),
            (1, float('-inf')), (10 ** 1000, 10 ** 1000),
        )
        for operands in (
            {}, {'observed': True}, {'expected': True},
            *({'observed': a, 'expected': b} for a, b in invalid_pairs),
        ):
            with self.subTest(operands=operands):
                result = evaluate_quality_checks([{
                    'id': 'sector', 'category': 'constraint', 'operator': 'equal',
                    'required': True, 'source': 'test.result', **operands,
                }])
                self.assertEqual(result['quality_status'], 'blocked')
                self.assertEqual(result['required_invalid_ids'], ['sector'])
                self.assertFalse(result['publication_eligible'])

    def test_equal_accepts_typed_scalar_evidence_without_numeric_rounding(self):
        for observed, expected, passed in (
            (True, True, True), (False, False, True), (False, True, False),
            (0, 0, True), (2, 2.0, True), (2.0, 2, True), (2, 3, False),
            ('su2', 'su2', True), ('sz', 'su2', False),
            (2 ** 53, 2 ** 53 + 1, False),
        ):
            with self.subTest(observed=observed, expected=expected):
                result = evaluate_quality_checks([
                    _check('sector', 'constraint', observed, 'equal', expected=expected),
                ])
                self.assertEqual(result['required_invalid_ids'], [])
                self.assertEqual(result['checks'][0]['status'], 'passed' if passed else 'failed')
                self.assertEqual(result['publication_eligible'], passed)

    def test_numeric_operators_require_finite_numbers_and_explicit_operands(self):
        for operator in (
            'finite', 'absolute_less_than', 'less_than',
            'less_than_or_equal', 'greater_than_or_equal',
        ):
            operands = ['observed'] if operator == 'finite' else ['observed', 'limit']
            for operand in operands:
                for missing, value in (
                    (True, None), (False, None), (False, True), (False, '1'),
                    (False, []), (False, {}), (False, float('nan')),
                    (False, float('inf')), (False, 10 ** 1000),
                ):
                    with self.subTest(operator=operator, operand=operand, missing=missing, value=value):
                        check = _check('number', 'constraint', 0, operator, limit=1)
                        if missing:
                            check.pop(operand)
                        else:
                            check[operand] = value
                        result = evaluate_quality_checks([check])
                        self.assertEqual(result['required_invalid_ids'], ['number'])
                        self.assertFalse(result['publication_eligible'])

    def test_numeric_operator_boundaries_preserve_valid_comparisons(self):
        for operator, observed, limit, passed in (
            ('finite', 0, None, True),
            ('absolute_less_than', -1, 1, False),
            ('absolute_less_than', -0.5, 1, True),
            ('less_than', -2, -1, True), ('less_than', 1, 1, False),
            ('less_than_or_equal', 1, 1, True),
            ('greater_than_or_equal', 0, 0, True),
            ('greater_than_or_equal', -1, 0, False),
        ):
            with self.subTest(operator=operator, observed=observed, limit=limit):
                check = _check('number', 'constraint', observed, operator)
                if operator != 'finite':
                    check['limit'] = limit
                result = evaluate_quality_checks([check])
                self.assertEqual(result['required_invalid_ids'], [])
                self.assertEqual(result['publication_eligible'], passed)

    def test_optional_invalid_evidence_is_recorded_without_blocking(self):
        result = evaluate_quality_checks([
            _check('optional', 'constraint', None, 'equal', required=False),
            _check('energy', 'constraint', -1.0, 'finite'),
        ])
        self.assertEqual(result['checks'][0]['status'], 'invalid')
        self.assertEqual(result['quality_status'], 'passed')
        self.assertTrue(result['publication_eligible'])

    def test_required_evidence_determines_review_or_block(self):
        energy = _check('energy_change', 'convergence', 2e-5, 'absolute_less_than', limit=1e-6)
        finite = _check('energy_finite', 'constraint', -1.0, 'finite')
        sector = _check('sector', 'constraint', False, 'equal', expected=True)
        missing = _check('missing_value', 'convergence', None, 'less_than', limit=1e-6)
        for checks, status, issue in (
            ([energy, finite], 'review_required', 'convergence_failed_ids'),
            ([sector], 'blocked', 'constraint_failed_ids'),
            ([missing], 'review_required', 'required_invalid_ids'),
        ):
            with self.subTest(issue=issue):
                result = evaluate_quality_checks(checks)
                self.assertEqual(result['quality_status'], status)
                self.assertFalse(result['publication_eligible'])
                self.assertEqual(result[issue], [checks[0]['id']])

    def test_missing_and_empty_check_lists_have_distinct_evidence_status(self):
        for checks, evidence, status, eligible in (
            (None, 'legacy_unavailable', 'legacy', None),
            ([], 'available', 'blocked', False),
        ):
            with self.subTest(checks=checks):
                result = evaluate_quality_checks(checks)
                self.assertEqual(result['evidence_status'], evidence)
                self.assertEqual(result['quality_status'], status)
                self.assertIs(result['publication_eligible'], eligible)


if __name__ == '__main__':
    unittest.main()
