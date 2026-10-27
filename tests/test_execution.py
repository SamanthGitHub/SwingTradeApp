from swingtradeapp.execution import AlpacaExecutionBridge, BracketOrder
from types import SimpleNamespace


def test_paper_simulation_order_dispatch():
    # Config without Alpaca keys should seamlessly use Paper Simulation
    cfg = SimpleNamespace(alpaca_api_key="", alpaca_secret_key="", alpaca_base_url="")
    bridge = AlpacaExecutionBridge(cfg)

    acct = bridge.get_account()
    assert acct["status"] == "ACTIVE"
    assert "Simulation" in acct["mode"]

    order = BracketOrder(
        symbol="AAPL",
        qty=50,
        side="buy",
        limit_price=220.0,
        stop_loss_price=215.0,
        take_profit_price=230.0,
        take_profit_2=237.5,
        setup_name="VCP Breakout",
    )

    res = bridge.submit_bracket_order(order)
    assert res["status"] == "accepted"
    assert res["symbol"] == "AAPL"
    assert res["qty"] == 50
    assert res["limit_price"] == 220.0
    assert res["take_profit_1"] == 230.0
    assert res["take_profit_2"] == 237.5
    assert "Simulation" in res["mode"]

