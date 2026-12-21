from datetime import date
import unittest
from unittest.mock import patch

from Service import chatbot_admin_tools as tools

TODAY = date(2026, 12, 20)
CONFIG = {'configurable': {'thread_id': 'admin-1'}}


class ChatbotPeriodTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        for target, value in (('today_kst', lambda: TODAY), ('spring_get', self.spring_get)):
            patcher = patch.object(tools, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        tools.begin_request('admin-1', 'token')
        self.addCleanup(tools.end_request, 'admin-1')

    def spring_get(self, config, path, params=None):
        self.calls.append((path, params))
        if path == '/get_recordAll':
            self.assertLess((date.fromisoformat(params['to']) - date.fromisoformat(params['from'])).days, 31)
            records = [
                {'plateNumber': '12가3456', 'entryTime': '2026-11-30T23:50:00', 'exitTime': '2026-12-01T00:50:00',
                 'status': 'EXITED', 'paymentState': 'UNPAID', 'feeAmount': 3000},
                {'plateNumber': '34나5678', 'entryTime': '2026-11-02T09:10:00', 'status': 'PARKED'},
            ]
            return [r for r in records if params['from'] <= r['entryTime'][:10] <= params['to']]
        if path == '/get_paymentAll':
            return [{'status': 'DONE', 'amount': 5000}, {'status': 'FAILED', 'amount': 9000}] if params['date'] == '2026-11-02' else []
        return {'/auth/user': {'id': 1, 'role': 'ROLE_ADMIN'}, '/get_admin': {'adminId': 1, 'branchId': 1},
                '/get_branch': {'branchId': 1, 'name': '강남점'}}[path]

    def tables(self):
        return tools._REQUESTS['admin-1']['tables']

    def test_parse_period(self):
        november = (date(2026, 11, 1), date(2026, 11, 30))
        for text in ('11월', '2026년 11월', '2026-11', '지난달', '올해 11월'):
            self.assertEqual(tools.parse_period(text), november, text)
        self.assertEqual(tools.parse_period('이번 달'), (date(2026, 12, 1), TODAY))
        self.assertEqual(tools.parse_period('11월 3일'), (date(2026, 11, 3),) * 2)
        self.assertEqual(tools.parse_period('10월', '11월'), (date(2026, 10, 1), date(2026, 11, 30)))
        self.assertEqual(tools.parse_month('작년 2월'), (date(2025, 2, 1), date(2025, 2, 28)))
        for args in (('13월',), ('2027년 1월',), ('12월', '11월'), ('1월', '12월')):
            with self.assertRaises(tools.ToolFailure, msg=args):
                tools.parse_period(*args)

    def test_november_report(self):
        answer = tools.get_period_report.func('11월', config=CONFIG)
        summary = dict(self.tables()[0]['rows'])
        self.assertEqual(summary['입차'], '2건')
        self.assertEqual(summary['그중 출차 완료'], '1건')
        self.assertEqual(summary['결제 완료 금액'], '5,000원')
        self.assertEqual(summary['평균 주차 시간'], '60분')
        self.assertEqual(summary['미정산 출차'], '1건')
        self.assertEqual(len(self.tables()[1]['rows']), 2)
        self.assertIn('강남점', answer)
        self.assertEqual(sum(path == '/get_paymentAll' for path, _ in self.calls), 30)

    def test_records_split_by_api_limit_and_sorted(self):
        tools.get_parking_records.func('10월', '11월', config=CONFIG)
        self.assertEqual(sum(path == '/get_recordAll' for path, _ in self.calls), 2)
        self.assertEqual([row[0] for row in self.tables()[0]['rows']], ['34나5678', '12가3456'])

    def test_vehicle_records_for_month(self):
        self.assertIn('1건', tools.get_vehicle_records.func('12가3456', '11월', config=CONFIG))

    def test_vehicle_records_default_is_this_week(self):
        tools.get_vehicle_records.func('12가3456', config=CONFIG)
        self.assertIn(('/get_recordAll', {'from': '2026-12-14', 'to': '2026-12-20'}), self.calls)


if __name__ == '__main__':
    unittest.main()
