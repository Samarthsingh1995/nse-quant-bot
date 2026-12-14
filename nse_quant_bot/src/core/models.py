from __future__ import annotations

from datetime import datetime, date
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Product(str, Enum):
    MIS = "MIS"
    CNC = "CNC"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MPP = "MPP"  # Market Price Protection (simulated as protected limit)


class OrderStatus(str, Enum):
    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class Regime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"


class ProfitStopMode(str, Enum):
    FLATTEN_AND_HALT = "FLATTEN_AND_HALT"
    BLOCK_NEW_AND_TRAIL = "BLOCK_NEW_AND_TRAIL"


class RejectReason(str, Enum):
    REJECTED_REGIME_MISMATCH = "REJECTED_REGIME_MISMATCH"
    REJECTED_ML_LOW_PROB = "REJECTED_ML_LOW_PROB"
    REJECTED_NEWS_SENTIMENT = "REJECTED_NEWS_SENTIMENT"
    REJECTED_SECTOR_CAP = "REJECTED_SECTOR_CAP"
    REJECTED_CORRELATION = "REJECTED_CORRELATION"
    REJECTED_POSITION_LIMIT = "REJECTED_POSITION_LIMIT"
    REJECTED_PORTFOLIO_HEAT = "REJECTED_PORTFOLIO_HEAT"
    REJECTED_SIZING_ZERO = "REJECTED_SIZING_ZERO"
    REJECTED_RATE_LIMIT = "REJECTED_RATE_LIMIT"
    REJECTED_INVALID_ORDER = "REJECTED_INVALID_ORDER"
    REJECTED_DUPLICATE_ORDER = "REJECTED_DUPLICATE_ORDER"
    HALTED_DAILY_PROFIT_TARGET = "HALTED_DAILY_PROFIT_TARGET"
    HALTED_DAILY_MAX_LOSS = "HALTED_DAILY_MAX_LOSS"
    HALTED_CONSECUTIVE_LOSSES = "HALTED_CONSECUTIVE_LOSSES"
    HALTED_PANIC_KILL_SWITCH = "HALTED_PANIC_KILL_SWITCH"
    HALTED_MARKET_CLOSED = "HALTED_MARKET_CLOSED"


class Bar(BaseModel):
    model_config = ConfigDict(frozen=True)
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str = "5m"


class Signal(BaseModel):
    symbol: str
    timestamp: datetime
    side: Side
    strategy: str
    confidence: float = Field(ge=0.0, le=1.0)
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    product: Product = Product.MIS
    regime: Optional[Regime] = None
    reason: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class Order(BaseModel):
    order_id: str
    client_order_id: str
    symbol: str
    side: Side
    quantity: int = Field(gt=0)
    order_type: OrderType = OrderType.MPP
    limit_price: float
    product: Product = Product.MIS
    status: OrderStatus = OrderStatus.NEW
    created_at: datetime
    strategy: str
    signal_timestamp: datetime
    tag: str = "NQBOT"
    filled_qty: int = 0
    avg_fill_price: Optional[float] = None
    reason: str = ""
    meta: dict[str, Any] = Field(default_factory=dict)


class Fill(BaseModel):
    fill_id: str
    order_id: str
    client_order_id: str
    symbol: str
    side: Side
    quantity: int
    price: float
    timestamp: datetime
    product: Product
    slippage: float = 0.0
    fees: float = 0.0
    strategy: str
    meta: dict[str, Any] = Field(default_factory=dict)


class Position(BaseModel):
    symbol: str
    side: Side
    quantity: int
    avg_entry_price: float
    entry_time: datetime
    product: Product = Product.MIS
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    trailing_stop: Optional[float] = None
    strategy: str = ""
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    mae: float = 0.0  # adverse excursion in INR
    mfe: float = 0.0  # favorable excursion in INR
    bars_held: int = 0
    last_price: Optional[float] = None
    breakeven_locked: bool = False


class TradeLog(BaseModel):
    trade_id: str
    symbol: str
    side: Side
    quantity: int
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    gross_pnl: float
    fees: float
    net_pnl: float
    r_multiple: Optional[float] = None
    strategy: str
    product: Product
    regime: Optional[Regime] = None
    ml_prob: Optional[float] = None
    exit_reason: str = ""
    mae: float = 0.0
    mfe: float = 0.0
    bars_held: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)


class RejectedSignal(BaseModel):
    timestamp: datetime
    symbol: str
    side: Optional[Side] = None
    strategy: str
    reason: RejectReason
    details: str = ""
    regime: Optional[Regime] = None
    ml_prob: Optional[float] = None
    meta: dict[str, Any] = Field(default_factory=dict)


class DailyState(BaseModel):
    trading_date: date
    session_start_equity: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    consecutive_losses: int = 0
    halted: bool = False
    halt_reason: Optional[RejectReason] = None
    profit_target_hit: bool = False
    max_loss_hit: bool = False
    orders_sent_this_second: int = 0
    orders_second_epoch: int = 0
