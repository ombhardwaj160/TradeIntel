"""Deterministic event-driven historical simulation backtesting engine."""

import pandas as pd
from typing import Optional, List, Dict, Any
from src.risk.models import RiskBudgetConfig, ProductType, TradeDirection
from src.risk.position_sizing import calculate_position_size
from src.risk.costs import calculate_indian_transaction_costs
from src.backtesting.execution import evaluate_bar_exit, ExitReason
from src.backtesting.portfolio import BacktestPortfolio
from src.backtesting.metrics import calculate_performance_metrics
from src.backtesting.strategies import BaseStrategy, StrategySignal
from src.backtesting.reports import BacktestReport


class BacktestEngine:
    """Orchestrates historical chronological simulation over canonical candle DataFrames."""

    def __init__(
        self,
        strategy: BaseStrategy,
        risk_config: RiskBudgetConfig,
        product_type: ProductType = ProductType.EQUITY_INTRADAY,
    ):
        self.strategy = strategy
        self.risk_config = risk_config
        self.product_type = product_type

    def run(
        self,
        df: pd.DataFrame,
        instrument_id: str = "UNKNOWN",
        timeframe: str = "1D",
    ) -> BacktestReport:
        """Execute the backtest synchronously bar by bar.
        
        Strict Non-Lookahead Execution Loop:
        1. Check exit conditions for existing open position using Bar i's High/Low/Open.
        2. If pending entry signal from Bar i-1 exists and no open position, fill at Bar i's OPEN.
        3. At Bar i CLOSE, update mark-to-market equity.
        4. If position is still empty, run Strategy on Bar i close to generate pending signal for Bar i+1.
        """
        if df.empty or len(df) < 5:
            raise ValueError("Insufficient candle data for backtest (minimum 5 bars required).")

        df = df.sort_values("timestamp").reset_index(drop=True)
        portfolio = BacktestPortfolio(initial_capital=self.risk_config.account_equity)

        pending_signal: Optional[StrategySignal] = None
        pending_signal_bar_idx: int = -1

        for i in range(len(df)):
            row = df.iloc[i]
            ts_str = str(row["timestamp"])
            b_open = float(row["open"])
            b_high = float(row["high"])
            b_low = float(row["low"])
            b_close = float(row["close"])

            # -------------------------------------------------------------
            # STEP 1: Process Exits for open position during Bar i
            # -------------------------------------------------------------
            if portfolio.open_position is not None:
                pos = portfolio.open_position
                holding_bars = i - pos.entry_index

                fill = evaluate_bar_exit(
                    direction=pos.direction,
                    entry_price=pos.entry_price,
                    stop_loss=pos.stop_loss,
                    target=pos.target,
                    bar_open=b_open,
                    bar_high=b_high,
                    bar_low=b_low,
                    bar_close=b_close,
                    timestamp_str=ts_str,
                )

                if fill is not None:
                    # Calculate exit costs
                    costs = calculate_indian_transaction_costs(
                        entry_price=pos.entry_price,
                        exit_price=fill.fill_price,
                        quantity=pos.quantity,
                        product_type=self.product_type,
                        slippage_pct=self.risk_config.slippage_pct,
                    )
                    portfolio.close_position(
                        exit_price=fill.fill_price,
                        exit_timestamp=ts_str,
                        exit_reason=fill.exit_reason or ExitReason.STOP_LOSS_HIT,
                        cost_breakdown=costs,
                        holding_bars=holding_bars,
                    )

            # -------------------------------------------------------------
            # STEP 2: Process Pending Entry Signal at Bar i OPEN
            # -------------------------------------------------------------
            if pending_signal is not None and portfolio.open_position is None:
                # Execute entry at Bar i Open (Next-Bar Execution Rule)
                entry_price = b_open

                # Apply position sizing
                try:
                    sizing = calculate_position_size(
                        entry_price=entry_price,
                        stop_loss_price=pending_signal.stop_loss,
                        config=self.risk_config,
                        direction=pending_signal.direction,
                        target_price=pending_signal.target,
                        product_type=self.product_type,
                    )
                    if sizing.quantity > 0:
                        portfolio.enter_position(
                            direction=pending_signal.direction,
                            entry_price=entry_price,
                            stop_loss=pending_signal.stop_loss,
                            target=pending_signal.target,
                            quantity=sizing.quantity,
                            timestamp_str=ts_str,
                            entry_index=i,
                        )
                except ValueError:
                    # Invalidated setup by opening gap past stop
                    pass

                pending_signal = None  # Signal consumed

            # -------------------------------------------------------------
            # STEP 3: Update Mark-to-Market Equity at Bar i Close
            # -------------------------------------------------------------
            portfolio.update_equity(current_close=b_close, timestamp_str=ts_str)

            # -------------------------------------------------------------
            # STEP 4: Generate Strategy Signals on Bar i Close for Bar i+1
            # -------------------------------------------------------------
            if portfolio.open_position is None and i < len(df) - 1:
                sig = self.strategy.generate_signal(df, i)
                if sig is not None:
                    pending_signal = sig
                    pending_signal_bar_idx = i

        # Close open position at final bar close if still held
        if portfolio.open_position is not None:
            last_row = df.iloc[-1]
            last_close = float(last_row["close"])
            last_ts = str(last_row["timestamp"])
            pos = portfolio.open_position
            costs = calculate_indian_transaction_costs(
                entry_price=pos.entry_price,
                exit_price=last_close,
                quantity=pos.quantity,
                product_type=self.product_type,
                slippage_pct=self.risk_config.slippage_pct,
            )
            portfolio.close_position(
                exit_price=last_close,
                exit_timestamp=last_ts,
                exit_reason=ExitReason.TIME_EXIT,
                cost_breakdown=costs,
                holding_bars=len(df) - pos.entry_index,
            )
            # Update final equity
            if portfolio.equity_curve:
                portfolio.equity_curve[-1]["equity"] = round(portfolio.equity, 2)
                portfolio.equity_curve[-1]["cash"] = round(portfolio.cash, 2)

        # Performance summary
        metrics = calculate_performance_metrics(
            initial_capital=self.risk_config.account_equity,
            trades=portfolio.trades,
            equity_curve=portfolio.equity_curve,
        )

        return BacktestReport(
            strategy_name=self.strategy.name,
            instrument_id=instrument_id,
            timeframe=timeframe,
            start_date=str(df["timestamp"].iloc[0]),
            end_date=str(df["timestamp"].iloc[-1]),
            total_bars=len(df),
            initial_capital=self.risk_config.account_equity,
            risk_pct_per_trade=self.risk_config.risk_pct_per_trade,
            slippage_pct=self.risk_config.slippage_pct,
            product_type=self.product_type.value,
            metrics=metrics,
            trades=portfolio.trades,
            equity_curve=portfolio.equity_curve,
        )
