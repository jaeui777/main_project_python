import unittest
from unittest.mock import patch
from Service.payment_summary import summarize_payments
from Service import chatbot_admin_tools as tools


class CouponPaymentSummaryTest(unittest.TestCase):
    def payments(self):
        return [dict(status='DONE', amount=0, originalAmount=8000, discountAmount=8000, memberCouponId=7),
                dict(status='DONE', amount=5000),
                dict(status='CANCELED', amount=0, discountAmount=9000, memberCouponId=8),
                dict(status='FAILED', amount=3000)]

    def test_free_coupon_is_settlement_but_not_revenue(self):
        result = summarize_payments(self.payments())
        self.assertEqual(result['total'], 5000)
        self.assertEqual(result['count'], 2)
        self.assertEqual(result['coupon_count'], 1)
        self.assertEqual(result['discount'], 8000)
        self.assertEqual(result['canceled'], 1)

    def test_old_response_and_no_payments(self):
        self.assertEqual(summarize_payments(None)['total'], 0)
        self.assertEqual(summarize_payments([dict(status='DONE', amount=6000)])['discount'], 0)

    def test_daily_tool_shows_actual_revenue_separately(self):
        config={'configurable': {'thread_id': 'coupon-report-test'}}
        tools.begin_request('coupon-report-test', 'test-token')
        try:
            with patch.object(tools, 'my_context', return_value={'branch': {'name': '강남점'}}), \
                 patch.object(tools, 'spring_get', return_value=self.payments()):
                answer=tools.get_daily_payment_total.func('2026-12-01', config=config)
                self.assertIn('5,000원',answer)
                self.assertIn('8,000원',answer)
                self.assertIn('무료쿠폰 0원 정산 포함',answer)
        finally:
            tools.end_request('coupon-report-test')


if __name__ == '__main__':
    unittest.main()
