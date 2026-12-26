"""Spring 결제 응답의 매출·쿠폰 할인 집계. 금액 산정/쿠폰 사용 처리는 Spring이 담당한다."""


def summarize_payments(payments):
    """DONE 정산만 합산한다. 쿠폰 할인은 매출에 더하지 않는다.

    count에는 무료쿠폰 0원 정산도 포함한다. 구버전 응답은 쿠폰 정보가 없는 것으로 처리한다.
    """
    result = dict(total=0, count=0, discount=0, coupon_count=0,
                  failed=0, canceled=0, waiting=0)
    for payment in payments or []:
        status = payment.get('status')
        if status == 'DONE':
            result['total'] += int(payment.get('amount') or 0)
            result['count'] += 1
            result['discount'] += int(payment.get('discountAmount') or 0)
            result['coupon_count'] += int(payment.get('memberCouponId') is not None)
        elif status == 'FAILED':
            result['failed'] += 1
        elif status == 'CANCELED':
            result['canceled'] += 1
        else:
            result['waiting'] += 1
    return result
