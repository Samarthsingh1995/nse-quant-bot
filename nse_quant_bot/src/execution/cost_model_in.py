from __future__ import annotations

from dataclasses import dataclass

from ..core.models import Product, Side


@dataclass
class CostBreakdown:
    brokerage: float
    stt: float
    exchange_txn: float
    sebi: float
    stamp_duty: float
    gst: float
    total: float


class IndiaCostModel:
    """Approximate NSE equity delivery/intraday statutory charges.

    Notes:
    - Brokerage is configurable and capped per order (common discount broker model).
    - STT differs for MIS (sell-side only) vs CNC (both sides).
    - GST is applied on brokerage + exchange txn + SEBI charges.
    - This is an execution-cost model for research realism, not a tax filing engine.
    """

    def __init__(
        self,
        brokerage_pct: float = 0.0003,
        brokerage_flat_max: float = 20.0,
        stt_intraday_sell_pct: float = 0.00025,
        stt_delivery_pct: float = 0.001,
        exchange_txn_pct: float = 0.0000297,
        sebi_turnover_pct: float = 0.000001,
        stamp_duty_buy_pct: float = 0.00015,
        gst_pct: float = 0.18,
    ) -> None:
        self.brokerage_pct = brokerage_pct
        self.brokerage_flat_max = brokerage_flat_max
        self.stt_intraday_sell_pct = stt_intraday_sell_pct
        self.stt_delivery_pct = stt_delivery_pct
        self.exchange_txn_pct = exchange_txn_pct
        self.sebi_turnover_pct = sebi_turnover_pct
        self.stamp_duty_buy_pct = stamp_duty_buy_pct
        self.gst_pct = gst_pct

    def brokerage(self, turnover: float) -> float:
        return min(self.brokerage_flat_max, turnover * self.brokerage_pct)

    def estimate(self, side: Side, price: float, quantity: int, product: Product) -> CostBreakdown:
        turnover = float(price) * int(quantity)
        brokerage = self.brokerage(turnover)
        exchange_txn = turnover * self.exchange_txn_pct
        sebi = turnover * self.sebi_turnover_pct

        if product == Product.MIS:
            stt = turnover * self.stt_intraday_sell_pct if side == Side.SELL else 0.0
            stamp = turnover * self.stamp_duty_buy_pct if side == Side.BUY else 0.0
        else:  # CNC delivery
            stt = turnover * self.stt_delivery_pct
            stamp = turnover * self.stamp_duty_buy_pct if side == Side.BUY else 0.0

        gst = (brokerage + exchange_txn + sebi) * self.gst_pct
        total = brokerage + stt + exchange_txn + sebi + stamp + gst
        return CostBreakdown(
            brokerage=round(brokerage, 6),
            stt=round(stt, 6),
            exchange_txn=round(exchange_txn, 6),
            sebi=round(sebi, 6),
            stamp_duty=round(stamp, 6),
            gst=round(gst, 6),
            total=round(total, 6),
        )
