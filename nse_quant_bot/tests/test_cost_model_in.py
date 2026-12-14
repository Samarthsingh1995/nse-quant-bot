from nse_quant_bot.src.execution.cost_model_in import IndiaCostModel
from nse_quant_bot.src.core.models import Side, Product


def test_intraday_buy_has_no_stt_but_has_stamp_and_gst():
    model = IndiaCostModel()
    cost = model.estimate(Side.BUY, price=100.0, quantity=100, product=Product.MIS)
    # turnover 10000
    assert cost.stt == 0.0
    assert cost.stamp_duty > 0
    assert cost.gst > 0
    assert cost.total > 0


def test_intraday_sell_has_stt_no_stamp():
    model = IndiaCostModel()
    cost = model.estimate(Side.SELL, price=100.0, quantity=100, product=Product.MIS)
    assert cost.stt == 2.5  # 0.025% of 10000
    assert cost.stamp_duty == 0.0


def test_delivery_both_sides_have_stt():
    model = IndiaCostModel()
    buy = model.estimate(Side.BUY, price=100.0, quantity=100, product=Product.CNC)
    sell = model.estimate(Side.SELL, price=100.0, quantity=100, product=Product.CNC)
    assert buy.stt == 10.0  # 0.1% of 10000
    assert sell.stt == 10.0
    assert buy.stamp_duty > 0
    assert sell.stamp_duty == 0.0


def test_brokerage_is_capped_at_flat_max():
    model = IndiaCostModel(brokerage_pct=0.0003, brokerage_flat_max=20.0)
    small = model.estimate(Side.BUY, price=100.0, quantity=10, product=Product.MIS)  # 1000 turnover
    big = model.estimate(Side.BUY, price=1000.0, quantity=1000, product=Product.MIS)  # 1,000,000 turnover
    assert small.brokerage < 20.0
    assert big.brokerage == 20.0
