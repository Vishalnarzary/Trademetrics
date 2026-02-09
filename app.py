import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Set page configuration
st.set_page_config(page_title="Trading Strategy Tearsheet", layout="wide")

@st.cache_data
def load_and_clean_data(filepath):
    """
    Loads and cleans the data from Excel.
    """
    try:
        # Read the file headerless to find "Deals" section
        df_raw = pd.read_excel(filepath, header=None)
        
        # Find start of Deals section
        match_row = df_raw[df_raw[0] == 'Time'].index
        if len(match_row) == 0:
            return None
        
        start_row = match_row[0]
        
        # Extract Deals
        df_deals = df_raw.iloc[start_row + 1:].copy()
        df_deals.columns = df_raw.iloc[start_row].values
        df_deals.reset_index(drop=True, inplace=True)
        
        # Filter valid rows
        df_deals = df_deals.dropna(subset=['Time'])
        
        # Conversions
        df_deals['Time'] = pd.to_datetime(df_deals['Time'], format='%Y.%m.%d %H:%M:%S', errors='coerce')
        
        numeric_cols = ['Profit', 'Commission', 'Swap', 'Balance', 'Price', 'Volume']
        for col in numeric_cols:
            if col in df_deals.columns:
                df_deals[col] = pd.to_numeric(df_deals[col], errors='coerce')
                
        return df_deals
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def calculate_metrics(df, comm_per_vol=4.0):
    """
    Calculates performance metrics.
    """
    if df is None or df.empty:
        return {}
        
    df = df.copy()
    df = df.sort_values('Time')
    
    
    # Apply Custom Commission (Dynamic)
    df['Simulated_Comm'] = 0.0
    # Apply to rows that are likely closed trades (Profit != 0 usually means close, or 'out')
    # Use 'out' direction if available for precision, fall back to Profit != 0
    if 'Direction' in df.columns:
        mask = df['Direction'].astype(str).str.lower() == 'out'
        df.loc[mask, 'Simulated_Comm'] = df.loc[mask, 'Volume'] * comm_per_vol
    else:
        mask = df['Profit'] != 0
        df.loc[mask, 'Simulated_Comm'] = df.loc[mask, 'Volume'] * comm_per_vol
        
    # Calculate Adjusted Balance
    # Adjusted Balance = Original Balance - Cumulative Simulated Commission
    df['Adjusted_Balance'] = df['Balance'] - df['Simulated_Comm'].cumsum()
    
    # Use Adjusted Balance for Metrics
    equity_df = df.dropna(subset=['Balance'])[['Time', 'Adjusted_Balance']].copy()
    equity_df.rename(columns={'Adjusted_Balance': 'Balance'}, inplace=True)
    
    if equity_df.empty:
        return {}
        
    equity_df.set_index('Time', inplace=True)
    daily_equity = equity_df.resample('D').last().fillna(method='ffill')
    daily_equity['returns'] = daily_equity['Balance'].pct_change().fillna(0)
    
    # Basic Metrics
    initial = daily_equity['Balance'].iloc[0]
    final = daily_equity['Balance'].iloc[-1]
    if initial == 0:
         initial = daily_equity[daily_equity['Balance'] != 0]['Balance'].iloc[0]
         
    total_return = (final - initial) / initial
    
    days = (daily_equity.index[-1] - daily_equity.index[0]).days
    if days == 0: days = 1
    years = days / 365.25
    cagr = (final / initial) ** (1 / years) - 1 if (initial > 0 and final > 0 and years > 0) else 0
    
    # Risk Metrics
    daily_vol = daily_equity['returns'].std()
    sharpe = (daily_equity['returns'].mean() / daily_vol) * np.sqrt(252) if daily_vol != 0 else 0
    
    neg_ret = daily_equity[daily_equity['returns'] < 0]['returns']
    downside = neg_ret.std()
    sortino = (daily_equity['returns'].mean() / downside) * np.sqrt(252) if downside != 0 else 0
    
    # Drawdown
    daily_equity['peak'] = daily_equity['Balance'].cummax()
    daily_equity['drawdown'] = (daily_equity['Balance'] - daily_equity['peak']) / daily_equity['peak']
    max_dd = daily_equity['drawdown'].min()
    
    # Trade Stats
    # Identify trades by 'Profit' != 0 or 'Direction' == 'out'
    # Start with dataframe copy to keep Simulated_Comm
    closed_trades = df[df['Profit'] != 0].copy()
    
    # Adjust Profit for trades
    closed_trades['Net_Profit'] = closed_trades['Profit'] - closed_trades['Simulated_Comm']
    
    total_trades = len(closed_trades)
    
    win_rate = 0
    avg_profit = 0
    avg_holding_min = 0 # Minutes
    
    if total_trades > 0:
        # Use Net Profit for win rate calculation
        wins = len(closed_trades[closed_trades['Net_Profit'] > 0])
        win_rate = wins / total_trades
        avg_profit = closed_trades['Net_Profit'].mean()
        
        # Avg Holding Period (Minutes)
        # Logic: Match 'in' and 'out' deals by Symbol using FIFO (First-In, First-Out)
        # Since we don't have a common Position ID, we assume sequential trades per symbol.
        if 'Direction' in df.columns:
            holding_times = []
            
            # Group by Symbol to avoid mixing trades from different pairs
            for symbol, sym_data in df.groupby('Symbol'):
                sym_data = sym_data.sort_values('Time')
                entry_stack = [] # Store timestamps of 'in' deals
                
                for idx, row in sym_data.iterrows():
                    direction = row['Direction']
                    if isinstance(direction, str):
                        direction = direction.lower()
                    
                    if direction == 'in':
                        entry_stack.append(row['Time'])
                    elif direction == 'out':
                        if entry_stack:
                            # Match with the earliest entry (FIFO)
                            entry_time = entry_stack.pop(0)
                            duration = (row['Time'] - entry_time).total_seconds() / 60
                            holding_times.append(duration)
            
            if holding_times:
                avg_holding_min = np.mean(holding_times)
    
    
    # Advanced Metrics
    longest_holding_min = 0
    if holding_times:
        longest_holding_min = np.max(holding_times)
        
    # Trade % Win/Loss (Relative to Balance at time of trade)
    # We need to associate closed trades with their balance impact
    # closed_trades df already exists
    best_trade_pct = 0
    worst_trade_pct = 0
    
    if not closed_trades.empty:
        # Calculate pre-trade balance for percentage impact
        # Balance column is post-trade. 
        # Pre-Trade Balance = Balance - Profit - Swap - Commission
        # Note: Swap/Comm might be separate or included in profit depending on broker. 
        # Standard: Profit is gross or net? Usually specific column. Balance reflects all.
        # Let's assume Balance change = Profit + Swap + Commission.
        # So Pre_Bal = Balance - (Profit + Swap + Commission)
        
        # Safe extraction of Net Profit (adjusted for commission)
        net_profits = closed_trades['Net_Profit'].fillna(0)
        
        # Pre-trade balance calculation needs to use the Adjusted Balance logic
        # But 'Balance' column in closed_trades is the Original raw balance.
        # We need the Adjusted Balance at that point effectively.
        # Adjusted Balance = Original Balance - Cumulative Comm.
        # Trade Pct = Net Profit / (Adjusted Balance PRE trade)
        
        # Let's map Adjusted Balance to these rows
        # We computed df['Adjusted_Balance'] earlier.
        # closed_trades is a copy, so let's join or assume index alignment if we didn't reset index.
        # We didn't reset index in calculate_metrics.
        
        # Get Adjusted Balance from original df using index
        adj_balances = df.loc[closed_trades.index, 'Adjusted_Balance']
        
        # This Adjusted Balance is POST trade (because the Balance column is post trade).
        # We need PRE trade adjusted balance.
        # Pre_Adj_Balance = Adj_Balance - Net_Profit
        # Wait. 
        # Adj_Balance = Bal - Comm_Cum
        # Net_Profit = Profit - Comm_Trade - Swap - Commission_Original
        # (Assuming Profit column is Gross Profit? Usually 'Profit' in these files is Net of trade price diff, but maybe not Swaps/Comm.)
        # The file has separate Swap and Commission cols. 
        # So Real Net Change = Profit + Swap + Comm + Other
        # And we added Simulated_Comm (as a cost).
        # So Total Net Change = (Profit + Swap + Comm) - Simulated_Comm
        
        swaps = closed_trades['Swap'].fillna(0) if 'Swap' in closed_trades.columns else 0
        comms = closed_trades['Commission'].fillna(0) if 'Commission' in closed_trades.columns else 0
        
        total_net_change = closed_trades['Profit'] + swaps + comms - closed_trades['Simulated_Comm']
        
        pre_trade_balance = adj_balances - total_net_change
        
        # Avoid division by zero
        pre_trade_balance = pre_trade_balance.replace(0, np.nan)
        
        trade_pcts = (total_net_change / pre_trade_balance)
        
        best_trade_pct = trade_pcts.max()
        worst_trade_pct = trade_pcts.min()
        
    # Frequency
    total_days = (df['Time'].max() - df['Time'].min()).days
    if total_days < 1: total_days = 1
    
    trades_per_day = total_trades / total_days
    trades_per_month = total_trades / (total_days / 30.44)

    return {
        'initial': initial,
        'final': final,
        'total_return': total_return,
        'cagr': cagr,
        'sharpe': sharpe,
        'sortino': sortino,
        'max_dd': max_dd,
        'total_trades': total_trades,
        'win_rate': win_rate,
        'avg_holding_min': avg_holding_min,
        'longest_holding_min': longest_holding_min,
        'best_trade_pct': best_trade_pct,
        'worst_trade_pct': worst_trade_pct,
        'trades_per_day': trades_per_day,
        'trades_per_month': trades_per_month,
        'daily_equity': daily_equity,
        'closed_trades': closed_trades
    }

# --- Main App ---
st.title("Strategy Performance Tearsheet")

# Sidebar for inputs
with st.sidebar:
    st.header("Settings")
    comm_input = st.number_input(
        "Commission per Volume ($)", 
        min_value=0.0, 
        max_value=100.0, 
        value=4.0, 
        step=0.5,
        help="Simulated commission subtracted from each trade based on volume."
    )

data_file = 'data.xlsx'
df = load_and_clean_data(data_file)

if df is not None:
    metrics = calculate_metrics(df, comm_per_vol=comm_input)
    
    if metrics:
        # Row 1: Key Performance
        st.subheader("Key Performance Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Return", f"{metrics['total_return']:.2%}")
        col2.metric("CAGR", f"{metrics['cagr']:.2%}")
        col3.metric("Sharpe Ratio", f"{metrics['sharpe']:.2f}")
        col4.metric("Max Drawdown", f"{metrics['max_dd']:.2%}", delta_color="inverse")
        
        # Row 2: Trade Stats
        st.subheader("Trade Statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Trades", metrics['total_trades'])
        col2.metric("Win Rate", f"{metrics['win_rate']:.2%}")
        col3.metric("Sortino Ratio", f"{metrics['sortino']:.2f}")
        col4.metric("Avg Holding", f"{metrics['avg_holding_min']:.0f} min")
        
        # Row 3: Advanced Details
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best Trade (%)", f"{metrics['best_trade_pct']:.2%}")
        col2.metric("Worst Trade (%)", f"{metrics['worst_trade_pct']:.2%}")
        col3.metric("Trades / Day", f"{metrics['trades_per_day']:.2f}")
        col4.metric("Trades / Month", f"{metrics['trades_per_month']:.1f}")
        
        # Row 4: Holding Details
        col1, col2 = st.columns(2)
        col1.metric("Longest Holding", f"{metrics['longest_holding_min']:.0f} min ({metrics['longest_holding_min']/60:.1f} hrs)")

        # Charts
        
        # Equity Curve
        st.subheader("Equity Curve")
        equity_df = metrics['daily_equity']
        fig_equity = px.line(equity_df, x=equity_df.index, y='Balance', title='Portfolio Balance Over Time')
        fig_equity.add_traces(go.Scatter(x=equity_df.index, y=equity_df['Balance'], fill='tozeroy', fillcolor='rgba(0,100,255,0.1)', mode='none', showlegend=False))
        st.plotly_chart(fig_equity, use_container_width=True)
        
        # Drawdown
        st.subheader("Drawdown")
        fig_dd = px.area(equity_df, x=equity_df.index, y='drawdown', title='Drawdown (%)')
        fig_dd.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig_dd, use_container_width=True)
        
        # Monthly Returns
        st.subheader("Monthly Returns")
        monthly_ret = equity_df['Balance'].resample('M').last().pct_change().dropna()
        monthly_df = pd.DataFrame({'Date': monthly_ret.index, 'Return': monthly_ret.values})
        monthly_df['Color'] = ['Positive' if x >= 0 else 'Negative' for x in monthly_df['Return']]
        
        fig_monthly = px.bar(monthly_df, x='Date', y='Return', color='Color', 
                             color_discrete_map={'Positive': 'green', 'Negative': 'red'},
                             title='Monthly Returns')
        fig_monthly.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig_monthly, use_container_width=True)
        
        # Data View
        with st.expander("View Trade History"):
            st.dataframe(metrics['closed_trades'])
            
    else:
        st.warning("Not enough data to calculate metrics.")
else:
    st.error("Could not load data.xlsx")
