"""공개 규정 DB와 로컬 모델을 사용하는 회원 검색 회귀 테스트."""
import os
import unittest


@unittest.skipUnless(os.getenv("RUN_CHATBOT_DB_TESTS") == "1", "로컬 규정 DB 필요")
class MemberRuleSearchTest(unittest.TestCase):
    def test_first_public_rule(self):
        from Service.chatbot_service import ADMIN_PREFIX, search_chunks

        cases = [
            ("무료 주차 시간은 얼마인가?", "최초회차무료"),
            ("기본 무료 주차 시간", "최초회차무료"),
            ("주차 몇 분까지 무료야?", "최초회차무료"),
            ("구매 없이 무료 주차 가능 시간", "최초회차무료"),
            ("방문 확인증 무료 주차 시간", "방문확인"),
            ("외부 제휴 주차장 무료 시간", "제휴"),
            ("VIP 무료 주차 시간", "VIP"),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                rows = search_chunks(query)
                self.assertTrue(rows)
                self.assertFalse(any(r["원문"].startswith(ADMIN_PREFIX) for r in rows))
                first = "".join(rows[0]["원문"].split())
                self.assertIn(expected, first.upper())
                if expected == "최초회차무료":
                    self.assertIn("30분이내출차", first)
