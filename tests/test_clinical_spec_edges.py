"""Boundary and negative cases derived from the December client specification."""
import copy
import unittest
import pandas as pd

from PineBioML.clinical import ClinicalDataset, ClinicalDataError, compute_results
from PineBioML.report.clinical_report import fixed_answer, validate_model_output


class SpecificationEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = ClinicalDataset()

    def data(self):
        return copy.deepcopy(self.dataset)

    def summary(self):
        return self.dataset.summary(1, '2024-04-25')

    def test_entered_date_gap(self):
        s = self.dataset.summary(1, '2024-12-31')
        self.assertEqual((s['entered_date'], s['index_date'], s['gap_days']),
                         ('2024/12/31', '2024/04/25', 250))

    def test_nearest_lab_tie_uses_earlier(self):
        data = self.data()
        labs = data.tables['UC_lab']
        labs = labs[~((labs.id == 1) & (labs.lab_item == 'fc'))]
        additions = pd.DataFrame([
            dict(id=1, lab_item='fc', lab_date=pd.Timestamp(d), lab_value=v, lab_unit='µg/g')
            for d, v in [('2024-04-24', 14), ('2024-04-26', 804)]])
        data.tables['UC_lab'] = pd.concat([labs, additions], ignore_index=True)
        value = data.summary(1, '2024-04-25')['labs']['fc']
        self.assertEqual((value['value'], value['gap_days']), (14, -1))

    def test_window_includes_90_excludes_91_both_directions(self):
        for gap in [-91, -90, 90, 91]:
            with self.subTest(gap=gap):
                data = self.data()
                labs = data.tables['UC_lab']
                labs = labs[~((labs.id == 1) & (labs.lab_item == 'fc'))]
                row = dict(id=1, lab_item='fc', lab_date=pd.Timestamp('2024-04-25') + pd.Timedelta(days=gap), lab_value=14, lab_unit='µg/g')
                data.tables['UC_lab'] = pd.concat([labs, pd.DataFrame([row])], ignore_index=True)
                value = data.summary(1, '2024-04-25')['labs']['fc']
                self.assertEqual(value['usable'], abs(gap) <= 90)

    def test_medications_and_events_strictly_before_index(self):
        for _, row in self.dataset.tables['UC_cpy'].iterrows():
            s = self.dataset.summary(row.id, row.date_cpy)
            index = pd.Timestamp(s['index_date'])
            for med in s['current_medications'] + s['past_medications']:
                self.assertLess(pd.Timestamp(med['start_date']), index)
            for med in s['current_medications']:
                self.assertTrue(med['end_date'] is None or pd.Timestamp(med['end_date']) >= index)
            for med in s['past_medications']:
                self.assertLess(pd.Timestamp(med['end_date']), index)
            for event in s['events']:
                self.assertLess(pd.Timestamp(event['date']), index)

    def test_same_day_medication_start_is_excluded(self):
        data = self.data()
        meds = data.tables['UC_med']
        row = meds.loc[meds.id == 1].iloc[0].copy()
        row['start_date'] = pd.Timestamp('2024-04-25')
        row['end_date'] = pd.NaT
        row['med_name'] = 'Same day synthetic medicine'
        data.tables['UC_med'] = pd.concat([meds, row.to_frame().T], ignore_index=True)
        s = data.summary(1, '2024-04-25')
        self.assertNotIn('Same day synthetic medicine', [m['name'] for m in s['current_medications']])

    def test_fractional_patient_number_rejected(self):
        with self.assertRaises(ClinicalDataError):
            self.dataset.summary(1.5, '2024-04-25')

    def test_unknown_patient_rejected(self):
        with self.assertRaises(ClinicalDataError):
            self.dataset.summary(999, '2024-04-25')

    def test_missing_partial_subscore_not_used_and_flagged(self):
        data = self.data()
        b = data.tables['UC_baseline']
        b.loc[b.id == 1, 'bl_mayo_b'] = float('nan')
        s = data.summary(1, '2024-04-25')
        self.assertIsNone(s['total_mayo'])
        self.assertFalse(s['partial_mayo']['usable'])
        self.assertTrue(any('Partial Mayo' in f and 'not recorded' in f for f in s['flags']))

    def test_missing_mes_is_flagged(self):
        data = self.data()
        c = data.tables['UC_cpy']
        c.loc[c.id == 1, [f'mes_{x}' for x in 'atdsr']] = float('nan')
        s = data.summary(1, '2024-04-25')
        self.assertIsNone(s['mes']['value'])
        self.assertTrue(any('MES' in f and 'not recorded' in f for f in s['flags']))

    def test_out_of_range_score_stops_patient(self):
        data = self.data()
        b = data.tables['UC_baseline']
        b.loc[b.id == 1, 'bl_mayo_s'] = 4
        with self.assertRaises(ClinicalDataError):
            data.summary(1, '2024-04-25')

    def test_duplicate_colonoscopy_stops_patient(self):
        data = self.data()
        c = data.tables['UC_cpy']
        data.tables['UC_cpy'] = pd.concat([c, c.loc[c.id == 1].iloc[:1]], ignore_index=True)
        with self.assertRaises(ClinicalDataError):
            data.summary(1, '2024-04-25')

    def test_missing_histology_row_stops_patient(self):
        data = self.data()
        h = data.tables['UC_histo']
        data.tables['UC_histo'] = h[~((h.id == 1) & (h.date_cpy == pd.Timestamp('2024-04-25')))]
        with self.assertRaises(ClinicalDataError):
            data.summary(1, '2024-04-25')

    def test_crp_fc_thresholds(self):
        cases = [(.49, 99, 'normal', 'within target', 'yes'),
                 (.5, 100, 'mildly elevated', 'grey zone', 'borderline'),
                 (.99, 199, 'mildly elevated', 'grey zone', 'borderline'),
                 (1, 199, 'elevated', 'grey zone', 'no'),
                 (.04, 200, 'normal', 'above target', 'no')]
        for crp, fc, crp_level, fc_level, biochemical in cases:
            with self.subTest(crp=crp, fc=fc):
                s = self.summary()
                s['labs']['crp']['value'] = crp
                s['labs']['fc']['value'] = fc
                compute_results(s)
                self.assertEqual((s['crp_level'], s['fc_level'], s['remission']['biochemical']),
                                 (crp_level, fc_level, biochemical))

    def test_fc_only_and_crp_only_are_asymmetric(self):
        s = self.summary(); s['labs']['crp']['usable'] = False
        compute_results(s)
        self.assertEqual(s['remission']['biochemical'], 'yes (FC only)')
        s = self.summary(); s['labs']['fc']['usable'] = False
        compute_results(s)
        self.assertEqual(s['remission']['biochemical'], 'not assessed')

    def test_clinical_remission_requires_no_bleeding(self):
        s = self.summary()
        s['partial_mayo']['value'] = 1
        s['partial_mayo']['subscores']['rectal bleeding'] = 1
        compute_results(s)
        self.assertEqual(s['remission']['clinical'], 'no')

    def test_mes_one_is_not_automatically_remission(self):
        s = self.summary(); s['mes']['value'] = 1
        s['labs']['fc']['value'] = 200
        compute_results(s)
        self.assertEqual(s['remission']['endoscopic'], 'no')

    def test_latest_tied_medications_choose_slower(self):
        s = self.summary()
        first = copy.deepcopy(s['current_medications'][0])
        first.update(name='Predonine', drug_class='steroid')
        second = dict(first, name='Imuran', drug_class='immunomodulator')
        s['current_medications'] = [first, second]
        compute_results(s)
        self.assertEqual(s['index_medication']['name'], 'Imuran')

    def test_equal_expected_times_defer_to_model(self):
        s = self.summary()
        first = copy.deepcopy(s['current_medications'][0])
        s['current_medications'] = [first, dict(first, name='Asacol')]
        s['mes']['value'] = 3
        s['partial_mayo']['value'] = 5
        compute_results(s)
        self.assertIsNone(s['index_medication'])
        self.assertEqual(s['adjustment']['result'], 'the model judges')

    def test_lower_bound_is_model_upper_bound_is_adjust(self):
        for elapsed, result in [(3.99, 'continue and reassess'), (4, 'the model judges'), (7.99, 'the model judges'), (8, 'adjust')]:
            s = self.summary(); s['mes']['value'] = 3; s['partial_mayo']['value'] = 5
            s['current_medications'][0]['elapsed_weeks'] = elapsed
            compute_results(s)
            self.assertEqual(s['adjustment']['result'], result)

    def test_no_current_medication_not_assessed(self):
        s = self.summary(); s['current_medications'] = []
        compute_results(s)
        self.assertEqual(s['adjustment']['result'], 'not assessed')

    def test_male_family_planning_applicability(self):
        s = self.summary(); s['sex'] = 'male'
        self.assertIsNone(fixed_answer(s, 'Q6.1', {}))
        for q in ['Q6.2', 'Q6.3']:
            self.assertTrue(fixed_answer(s, q, {}).startswith('Not applicable:'))

    def test_empty_model_answer_rejected(self):
        with self.assertRaises(ValueError):
            validate_model_output(dict(answer='', rationale='', evidence=[], flags=[]), [])

    def test_non_string_evidence_statement_rejected(self):
        source = dict(source_id='test', text='An exact supporting passage of sufficient length.', bibliography='Society 2026', source='test.pdf')
        result = dict(answer='Answer', rationale='Rationale', flags=[], evidence=[dict(source_id='test', quote=source['text'], statement=123, citation='Society, 2026', year=2026)])
        with self.assertRaises(ValueError):
            validate_model_output(result, [source])


if __name__ == '__main__':
    unittest.main()
